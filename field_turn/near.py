"""Apply short, unambiguous, motion-consistent matches on top of the previous display."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from track_pool import follow,score
from track_pool.score import verified,ctl,MODES
from motion_consistency.evaluate import summarize
from . import audit,predict
from .collect import HERE,hashfile,manifest,get,pm,save,read


def signature():
    return dict(prior=audit.signature(),matches=predict.signature(),near=hashfile(HERE/'near.py'),
                follow=hashfile(HERE.parent/'track_pool'/'follow.py'))


def peaks(x):
    w=np.minimum(x['route'],x['session'])
    z=x['z']
    if not (z.shape==w.shape and np.isfinite(z).all() and np.isfinite(w).all()):
        raise ValueError('Invalid location hypotheses')
    t=np.arange(len(w))
    j=w.argmax(1)
    best=w[t,j]
    distance=abs(z-z[t,j,None])
    rival=np.where(distance>5.,w,0.).max(1)
    support=np.where(distance<2.5,w**2,0.)
    center=(z*support).sum(1)/support.sum(1).clip(1.e-9)
    return dict(best=best,rival=rival,w=w,center=center,z=z,level=x['level'])


def proposal(w,x):
    s=w['screen']
    f=s[:,2]
    n=len(f)
    t=np.arange(n)
    valid=(~w['take'])&np.isfinite(s).all(1)&(x['level']==f)&(w['level']==f)
    start=np.maximum.accumulate(np.where(np.r_[True,(f[1:]!=f[:-1])|~valid[1:]|~valid[:-1]],t,0))
    location=s[:,0]+1j*s[:,1]
    rival=np.maximum(x['rival'],np.where(abs(location[:,None]-x['z'])<=3.,x['w'],0.).max(1))
    select=valid&(x['best']>=.65)&(x['best']-rival>=.30)
    j=t[:,None]-np.array([2,4,6])
    ok=j>=start[:,None]
    j=j.clip(0)
    move=np.cumsum(w['active'])
    dist=abs(x['center'][j]+move[:,None]-move[j]-x['center'][:,None])
    agree=ok&(x['best'][j]>=.35)&(dist<=4.)
    return valid,select,agree.sum(1),x['center']


def playback(w,gates,require,once):
    valid,select,n,z=gates
    c=follow.Follow(once=once)
    view=[]
    enabled=0
    for x,v,ok,ready,loc in zip(w['screen'],w['active'],valid,select&(n>=require),z,strict=True):
        a,_,on=c.step(x,v,ok,ready,loc,0j)
        enabled+=int(on)
        view.append(a)
    return np.asarray(view),enabled


def main():
    src=signature()
    matches=predict.matches()
    controls=ctl.load_control()
    prior=score.predictions()
    data=manifest()
    meta=dict(source=src,weights=matches['weights'],modes={})
    rows={m:[] for m in MODES}
    motions={m:{} for m in MODES}
    events={m:Counter() for m in MODES}
    people=[]
    for i,job in enumerate(pm.jobs()):
        p={k:peaks(verified(predict.path(job,k),matches['files'])) for k in predict.ARMS}
        d=get(job,data)
        for mode in MODES:
            w=verified(ctl.path(job,mode),controls)
            old=verified(score.file(job,mode,False),prior)
            s=follow.render(w,old,'single')[0]
            w=dict(w,screen=s)
            views=dict(baseline=s)
            for arm,x in p.items():
                gates=proposal(w,x)
                for suffix,n,immediate in [('',1,True),('_twice',2,True),('_wait',1,False)]:
                    key=arm+suffix
                    views[key],count=playback(w,gates,n,immediate)
                    events[mode][key]+=count
            for key,v in views.items():
                motions[mode].setdefault(key,Counter()).update(ctl.motion(w,v))
            rows[mode].append(ctl.score_walk(job,d,views))
            if mode=='full':
                with np.load(pm.source(job),allow_pickle=False) as f:
                    people.append(audit.details(job,d,w,f['POSI']))
        if i%15==14:
            print('walks',i+1,flush=True)
    for m in MODES:
        print(m,flush=True)
        out=summarize(rows[m],motions[m])
        strata=audit.aggregate(rows[m],people)
        if strata['baseline']!=read('audit')['modes'][m]['single']:
            raise ValueError('Baseline mismatch')
        meta['modes'][m]=dict(out,strata=strata,active=events[m])
    if signature()!=src:
        raise ValueError('Changed proposal')
    save('near',meta)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
