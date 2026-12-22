"""Paired assessment after every score and decision has been finalized."""
from collections import Counter
import json
import numpy as np
from threadpoolctl import threadpool_limits
from field_turn.audit import details,aggregate
from wall_field.diagnose import window
from turn_arrival.evaluate import measure
from . import predict,control,prepare as p,train


def version():
    return dict(prediction=predict.version(),**{k:p.hashfile(p.HERE/(k+'.py')) for k in ('control','evaluate')})


def previous():
    return json.loads((p.HERE.parent/'wall_field'/'metrics.json').read_text('utf8'))['modes']


def previous_cases(s,i,truth,table):
    base=table['baseline']
    f=s[:,2]
    z=s[:,0]+1j*s[:,1]
    tags=[]
    for j,t in enumerate(i):
        if base[j,1]:
            tags.append('success')
        elif not base[j,2]:
            tags.append('wrong_level')
        else:
            near=(f==f[t])&(abs(z-truth[j])<=5.)
            tags.append(window(near,t,10))
    return np.array(tags)


def audit(tags,i,truth,r,diag,views,table):
    d=abs(r['z'][i]-truth[:,None])
    pool=((d<=5.)&r['valid'][i]).any(1)
    first=(abs(diag['first'][i]-truth)<=5.)&(diag['peak'][i]>0)
    elected=(abs(diag['goal'][i]-truth)<=5.)&(diag['conf'][i]>0)
    same=table['baseline'][:,2].astype(bool)
    pool&=same
    first&=same
    elected&=same
    out={}
    for k in np.unique(tags):
        mask=tags==k
        hit=table['baseline'][:,1].astype(bool)
        n=Counter(marks=int(mask.sum()),receiver=int(r['radio'][i][mask].sum()),
                  pool=int(pool[mask].sum()),best=int(first[mask].sum()),elected=int(elected[mask].sum()),
                  requested=int(diag['trust'][i][mask].sum()),
                  trusted_near=int((diag['trust'][i]&elected&mask).sum()))
        for name in views:
            good=table[name][:,1].astype(bool)
            n[name+'_gain']=int((good&~hit&mask).sum())
            n[name+'_loss']=int((~good&hit&mask).sum())
        out[str(k)]=n
    return out


def summarize(rows,people,stats,changes,fmt,prior):
    score=p.c.ctl.summary(rows)
    if any(score['baseline'][k]!=v for k,v in prior.items() if k!='vs_baseline'):
        raise ValueError('Different prior')
    for k,s in score.items():
        stat=stats[k]
        stat['ratio']=round(stat.pop('distance')/stat.pop('imu'),6)
        if (s['floor_count']!=prior['floor_count'] or s['references']!=691 or
            s['changes']!=98 or s['missing'] or changes[k]['changed_ticks']):
            raise ValueError('Unexpected marker or floor differences')
        for m in ('gain','loss'):
            if sum(v[k+'_'+m] for v in fmt.values())!=s['vs_baseline']['5m'][m]:
                raise ValueError('Count mismatch')
    return dict(scores=score,strata=aggregate(rows,people),motion=stats,changes=changes,cases=fmt)


def replay(run,source):
    old=previous()
    files=p.c.load('control')
    result=dict(source=source,checks=0,modes={})
    stats={m:{} for m in p.c.MODES}
    changes={m:{} for m in p.c.MODES}
    fmt={m:{} for m in p.c.MODES}
    rows={m:[] for m in p.c.MODES}
    people=[]
    for n,job in enumerate(p.pm.jobs()):
        w=p.c.inputs(job,files['files'])
        recordings={}
        for j,m in enumerate(p.c.MODES):
            s=w[m]
            v=w['v'][j]
            r,views,diag=run(job,m,s,v)
            measure(dict(screen=s,active=v),views,stats[m],changes[m])
            recordings[m]=(r,views,diag)
            result['checks']+=1
        with np.load(p.pm.source(job),allow_pickle=False) as raw:
            y=raw['POSI']
        i,truth=p.pm.clock(w,y)
        people.append(details(job,w,dict(screen=w['full'],active=w['v'][0]),y))
        for m,(r,views,diag) in recordings.items():
            record=p.c.ctl.score_walk(job,w,views)
            rows[m].append(record)
            tags=previous_cases(w[m],i,truth,record[1])
            for key,counts in audit(tags,i,truth,r,diag,views,record[1]).items():
                fmt[m].setdefault(key,Counter()).update(counts)
    for m in p.c.MODES:
        q=summarize(rows[m],people,stats[m],changes[m],fmt[m],old[m]['scores']['baseline'])
        result['modes'][m]=q
        for k,s in q['scores'].items():
            a=s['vs_baseline']['5m']
            print(m,k,s['pass3'],s['pass5'],a['gain'],a['loss'],s['changes_joint'],stats[m][k]['reverse'],flush=True)
    return result


def stream(meta,job,m):
    mode='full' if m=='fast' else m
    return p.c.verified(predict.file(job,mode),meta['files'])


def prefix(views,diag,a,d,n):
    for group,early in [(views,a),(diag,d)]:
        for k in group:
            np.testing.assert_allclose(group[k][:n],early[k],atol=1.e-7,rtol=0)


def main():
    src=version()
    meta=predict.ready()
    def run(job,m,s,v):
        r=stream(meta,job,m)
        views,diag=control.solve(s,v,r)
        n=len(s)//2
        a,d=control.solve(s[:n],v[:n],{k:x[:n] for k,x in r.items()})
        prefix(views,diag,a,d,n)
        return r,views,diag
    result=replay(run,src)
    result['prediction']={k:v for k,v in meta.items() if k!='files'}
    result['training']=train.trained()[0]
    if result['checks']!=252 or version()!=src:
        raise ValueError('Invalid replay')
    (p.HERE/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n','utf8',newline='\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
