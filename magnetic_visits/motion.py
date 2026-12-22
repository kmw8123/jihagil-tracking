"""Test identical past-only inertial smoothing with and without magnetic or radio updates."""
import numpy as np
from threadpoolctl import threadpool_limits
from .replay import HERE,OUT,sha,train,rec,base,baseline,measure,tables,evaluate,json
from . import smooth,stability
from anchor_memory import base as b
from signal_sequence import predict
from cross_support import control


def filter_view(s,v,amount):
    goal=s[:,0]+1j*s[:,1]
    out=s.copy()
    last=goal[0]
    for i in range(1,len(v)):
        if s[i-1,2]==s[i,2]:
            proposal=last+v[i]
            target=proposal+amount*(goal[i]-proposal)
        else:
            target=goal[i]
        step=target-last
        last+=step*min(1.,1.5/max(1.e-9,abs(step)))
        out[i,:2]=last.real,last.imag
    return out


def offset(s,adjusted,amount=.4):
    base=s[:,0]+1j*s[:,1]
    diff=adjusted[:,0]+1j*adjusted[:,1]-base
    out=s.copy()
    state=0j
    last=base[0]
    for i in range(1,len(s)):
        if s[i-1,2]!=s[i,2]:
            state=0j
        else:
            state+=(diff[i]-state)*amount
        step=base[i]+state-last
        last+=step*min(1.,1.5/max(1.e-9,abs(step)))
        out[i,:2]=last.real,last.imag
    return out


def views(s,v,adjusted):
    a=dict(baseline=s,corrected=adjusted,plain=filter_view(s,v,.4))
    a['offset']=offset(s,adjusted)
    for tag,alpha in [('smooth',.4),('light',.6),('heavy',.25)]:
        a[tag]=filter_view(adjusted,v,alpha)
    return a


def version():
    return dict(mobile=stability.signature(),prior=sha(HERE/'stability.json'),
                radio=sha(HERE.parent/'cross_support/metrics.json'),motion=sha(HERE/'motion.py'),
                plan=sha(HERE/'MOTION.md'),controller=sha(HERE.parent/'cross_support/control.py'))


def main():
    src=version()
    archive=b.Archive()
    old=predict.ready()
    anchors=json.loads((OUT/'outputs.json').read_text('utf8'))
    phone=json.loads((HERE/'stability.json').read_text('utf8'))
    wifi=json.loads((HERE.parent/'cross_support/metrics.json').read_text('utf8'))
    if phone['source']!=src['mobile'] or anchors['source']!=src['mobile']['prior']:
        raise ValueError('Mobile source changed')
    if wifi['weights']!=dict(landmark=old['weights'],alignment=archive.weights['weights']):
        raise ValueError('Radio source changed')
    saved=base.read_cache()
    rows,motion,switches=({m:{} for m in ('both','rotation','full','fast')} for _ in range(3))
    groups,ids=[],{}
    checked=0
    for job in b.p.pm.jobs():
        year,part,i=job
        if part!='validation':
            raise ValueError('Development only')
        w=archive.raw(job)
        path=OUT/f'{year}-{i}.npz'
        f=rec.file(year,i)
        if sha(path)!=anchors['files'][path.name] or sha(f)!=saved['files'][f.name]:
            raise ValueError('Prediction changed')
        with np.load(baseline.path(job),allow_pickle=False) as data:
            vec=data['v']
        with np.load(path,allow_pickle=False) as data:
            r=dict(data)
        frozen={}
        for m in rows:
            if m in ('both','rotation'):
                with np.load(f,allow_pickle=False) as data:
                    s=data[m]
                    np.testing.assert_allclose(w['t'],data['t'],atol=1.e-7,rtol=0.)
                v=vec
                adj=smooth.compare(s,v,r)['brake']
            else:
                v=w['v'][b.MODES.index(m)]
                reference=b.evaluation.stream(old,job,m)
                a,prior,_=b.policy.choose(w[m],v,b.c.load(job,m,archive.retrieval),b.ds.load(job,m,archive.weights))
                s=prior['strict']
                adj=control.choose(s,v,reference,a)[0]['guard']
            all_views=views(s,v,adj)
            end=len(s)//2
            short=views(s[:end],v[:end],adj[:end])
            for k,x in all_views.items():
                np.testing.assert_array_equal(short[k],x[:end])
                if (not np.isfinite(x).all() or (s[:,2]!=x[:,2]).any()
                    or abs(np.diff(b.xy(x))).max()>1.50001):
                    raise ValueError('Bad output')
            measure(dict(screen=s,active=v),all_views,motion[m],switches[m])
            frozen[m]=all_views
            checked+=1
        with np.load(rec.source(year,i),allow_pickle=False) as data:
            y=data['POSI']
        points=base.points(y)
        code=year,min(points,points[::-1])
        groups.extend([ids.setdefault(code,len(ids))]*(len(y)-1))
        for m,a in frozen.items():
            for k,x in a.items():
                rows[m].setdefault(k,[]).append(evaluate(w['t'],x,y,rec.geo(year)[0]['origin']))
    report={}
    for m in rows:
        data={k:np.vstack(v) for k,v in rows[m].items()}
        stats={k:tables(v) for k,v in data.items()}
        diff={t:{k:base.paired(data[t],a,np.array(groups)) for k,a in data.items()}
              for t in ('baseline','corrected')}
        ref=(phone if m in ('both','rotation') else wifi)['modes'][m]['scores']
        for k,s in stats.items():
            v=motion[m][k]
            v['ratio']=round(v.pop('distance')/v.pop('imu'),6)
            if k in diff:
                oldscore=ref['baseline' if k=='baseline' else ('brake' if m in ('both','rotation') else 'guard')]
                if any(s[tag]!=oldscore[tag] for tag in ('pass3','pass5','changes_joint','floor_count')):
                    raise ValueError(('Reference mismatch',m,k))
            print(m,k,s['pass3'],s['pass5'],s['changes_joint'],v['reverse'],v['reverse_2s'],v['move_then_stop'])
        report[m]=dict(scores=stats,motion=motion[m],paired=diff)
    if checked!=252 or len(ids)!=25 or version()!=src:
        raise ValueError('Checks')
    train.dump(HERE/'motion.json',dict(source=src,checks=checked,modes=report))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
