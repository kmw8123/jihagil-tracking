"""Post-score the launch policy at consecutive reference times. No new estimation rules."""
from collections import Counter,defaultdict
import hashlib
import numpy as np
from threadpoolctl import threadpool_limits
from tracking.train import xy
from . import policy as p,read,save,stamp,check,SITES

j=p.j
e=p.e
OTHER=('prior','recovery','adaptive')


def version():
    return p.version()|stamp('change.py CHANGE.md policy.json ../tracking/train.py')


def age_bin(age):
    if age is None:
        return 'none'
    if not np.isfinite(age) or age<0:
        raise ValueError('Invalid age')
    return next((str(n) for n in (2,5,10) if age<=n),'later')


def component(actual,displayed):
    if (actual.shape!=(2,) or displayed.shape!=(2,) or not np.isfinite(actual).all()
            or not np.isfinite(displayed).all()):
        raise ValueError('Invalid displacement')
    a,b=np.linalg.norm(actual),np.linalg.norm(displayed)
    if min(a,b)<1.:
        return 'short'
    delta=actual-displayed
    return 'angle' if np.dot(delta,delta)>2*(a-b)**2 else 'length'


def explain(t,paths,y,origin):
    out=defaultdict(Counter)
    if (len(t)<1 or not np.isfinite(t).all() or not np.allclose(np.diff(t),.5,atol=1.e-6,rtol=0.)
            or y.ndim!=2 or y.shape[1]<4 or len(y)<2 or not np.isfinite(y[:,:4]).all()
            or not (np.diff(y[:,0])>0).all()):
        raise ValueError('Invalid comparison')
    ix=t.searchsorted(y[1:,0],side='right')-1
    if (ix<0).any() or (np.diff(ix)<=0).any() or np.any(y[1:,0]-t[ix]>.501):
        raise ValueError('Not aligned')
    a=paths['fusion']
    results={}
    for name in ('fusion',*OTHER):
        v=paths[name]
        if v.shape!=(len(t),3) or not np.array_equal(v[:,2],a[:,2]):
            raise ValueError('Different floors')
        results[name]=e.markers(t,v,y,origin)
    truth=xy(y,origin)
    error=a[ix,:2]-truth[1:]
    steps=np.diff(truth,axis=0)
    shown=np.diff(np.vstack((truth[0],a[ix,:2])),axis=0)
    distance=np.linalg.norm(error,axis=1)
    np.testing.assert_allclose(distance,results['fusion'][:,0],rtol=0,atol=1.e-6)
    displacement=np.linalg.norm(np.diff(np.vstack((np.zeros(2),error)),axis=0),axis=1)
    changes=np.flatnonzero(np.diff(np.r_[y[0,3],a[:,2]])!=0)
    last=-1
    correct=True
    for k,(idx,(d,level,changed)) in enumerate(zip(ix,results['fusion'],strict=True)):
        n=changes.searchsorted(idx,'right')
        switches=n-changes.searchsorted(last,'right')
        age=age_bin(y[k+1,0]-t[changes[n-1]] if n else None)
        previous='known' if not k else 'hit' if correct else 'miss'
        state='new' if changed else 'same'
        row=Counter(marks=1,pass3=int(level and d<=3.),vector5=int(displacement[k]<=5.))
        correct=bool(level and d<=5.)
        if correct:
            row['pass5']=1
        elif level:
            row['xy']=1
            row['xy_'+component(steps[k],shown[k])]=1
            row['xy_vector5']=int(displacement[k]<=5.)
            candidates=[name for name in OTHER if results[name][k,0]<=5.]
            row['xy_any']=int(bool(candidates))
            for name in candidates:
                row['xy_'+name]=1
        else:
            row['both' if d>5. else 'level']=1
            before=a[last,2] if last>=0 else y[0,3]
            row['unchanged_wrong' if a[idx,2]==before else 'changed_wrong']=1
        row['multiple']=int(switches>1)
        row['no_switch']=int(switches==0)
        for key in ('all',state,state+'_'+previous,state+'_age_'+age):
            out[key].update(row)
        last=idx
    return out


def predictions():
    sig=p.post.ready()
    mr=j.g.r.ready()
    original=j.ready('original')
    frozen=e.d.prior.ready('phone')
    files=j.r.g.p.ready()
    for site in SITES:
        materials=None
        for i in range(j.g.rec.N[site]):
            job=(site,'validation',i)
            with np.load(j.g.rec.source(site,i),allow_pickle=False) as f:
                active=p.available(f['POSI'][0,0],f['PRES'])
            base=e.d.prior.load('phone',site,i,frozen)
            if active:
                views=j.load('original',site,i,original)
            else:
                if materials is None:
                    net=j.r.s.r.load(site)
                    grid,keys=j.r.g.survey(j.r.g.p.train(site,files),net,'research')
                    graph=j.r.predict.transition.Map(j.r.learn.load(site),net)
                    materials=(net,grid,keys,graph,j.r.s.Atlas(net))
                net,grid,keys,graph,atlas=materials
                a=j.g.r.load(site,i,mr)
                np.testing.assert_array_equal(a['t'],base['t'])
                cur=dict(t=a['t'],base=p.post.load(site,i,sig),v=a['v'])
                w=j.r.g.p.load(job,files)
                obs=j.live.inputs('full',w,job,keys,hashlib.sha256())
                prob,fresh=j.r.predict.score_stream(obs,cur,net,'research',keys)
                views=j.apply(cur,prob,fresh,atlas,grid,graph)
            yield site,i,active,base['t'],views,base['origin']
    check(sig==p.post.ready() and mr==j.g.r.ready() and original==j.ready('original')
          and frozen==e.d.prior.ready('phone') and files==j.r.g.p.ready(),'Changed predictions')


def main():
    src=version()
    expected=read('policy')
    groups={k:defaultdict(Counter) for k in ('all','removed','absent')}
    total=Counter()
    for site,i,active,t,views,origin in predictions():
        diag=explain(t,views,e.ev.truth(site,i),origin)
        total.update(e.counts(views['fusion']))
        total.update(barometer=int(active))
        for k in ('all','removed' if active else 'absent'):
            for label,row in diag.items():
                groups[k][label].update(row)
    for key,x in groups.items():
        r=expected['groups'][key]['scores']['policy']
        z=x['all']
        check((z['pass3'],z['pass5'],z['marks'],z['xy'],z['both'],z['level'],x['new']['pass5'])==
              tuple(r[k] for k in ('pass3','pass5','references','wrong_xy_only','wrong_both',
                                   'wrong_floor_only','changes_joint')),'Mismatched scores')
    check(src==version() and total==expected['counts'],'Changed inputs')
    for k,x in sorted(groups['all'].items()):
        print(k,[x[v] for v in ('marks','pass5','xy','both','level','xy_vector5','xy_any')])
    save('change',dict(source=src,groups=groups))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
