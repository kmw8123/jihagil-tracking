"""Retrospective only. Count feasible forced interventions, never feed them to a predictor."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from .storage import (HERE,hashfile,ctl,version,save,inputs,get,pm,base,sensors,
                      previous,predict,verified)


def signature():
    return dict(version('bound'),previous=hashfile(HERE.parent/'field_turn'/'metrics.json'))


def cases(w,arms,i,q,f):
    s=w['screen']
    p=ctl.pos(s)
    valid=(w['level']==s[:,2])&~w['take']
    start=np.maximum.accumulate(np.where(np.r_[True,~valid[:-1]|~valid[1:]|
                                           (s[1:,2]!=s[:-1,2])],np.arange(len(p)),0))
    v=w['active']
    m=np.cumsum(v)
    a=np.concatenate([d['route']*(d['level']==s[:,2])[:,None] for d in arms.values()],axis=1)
    z=np.concatenate([d['z'] for d in arms.values()],axis=1)-m[:,None]
    error=abs(p[i]-q)
    selected=(s[i,2]==f)&(error>5.)
    for j,target,dist in zip(i[selected],q[selected],error[selected],strict=True):
        c=Counter(count=1)
        if not valid[j]:
            yield c,dist
            continue
        lo=max(start[j],j-40)
        t=np.arange(lo,j)
        can=abs(p[t]-target)<=5.+(j-t)*1.5
        if can.any():
            c['distance_only']=1
        use=(a[t]>0)&can[:,None]&(abs(z[t]+m[j]-target)<=5.)
        h,k=np.nonzero(use)
        if not len(h):
            yield c,dist
            continue
        c['near']=1
        seed=t[h]
        strength=a[seed,k]
        point=z[seed,k]
        x=p[seed].copy()
        def supported(k):
            return ((a[k]>=.35)&(abs(z[k]-point[:,None])<=4.)).any(1)
        earlier=np.zeros(len(seed),int)
        for lag in (2,4,6):
            earlier+=(seed-lag>=start[j])&supported((seed-lag).clip(0))
        latest=seed.copy()
        live=np.ones(len(seed),bool)
        for k in range(int(seed.min())+1,j+1):
            eligible=seed<k
            change=point+m[k]-x
            step=1. if abs(v[k])<.2 else 1.5
            x+=eligible*change*np.minimum(1.,step/abs(change).clip(1.e-7))
            live&=(k-latest<=4)
            match=(a[k]>=.35)&(abs(z[k]-point[:,None])<=4.)
            latest=np.where(eligible&match.any(1),k,latest)
        finish=abs(x-target)<=5.
        good=strength>=.65
        last=j-seed
        c['finish']=int(finish.any())
        for sec in (2,4,8,12,20):
            possible=finish&(last<=sec*2)
            c['any_'+str(sec)]=int(possible.any())
            c['high_'+str(sec)]=int((possible&good).any())
        c['endorsed']=int((finish&(earlier>=1)).any())
        c['twice']=int((finish&(earlier>=2)).any())
        c['strong_prior']=int((finish&good&(earlier>=1)).any())
        c['renewed']=int((finish&good&(earlier>=1)&live).any())
        yield c,dist


def main():
    src=signature()
    info=inputs()
    files=predict.matches()['files']
    ref=previous()['reach']['modes']
    log=dict(source=src,modes={})
    for job in pm.jobs():
        arms={k:verified(predict.path(job,k),files) for k in predict.ARMS}
        arms.update(sensors(job,info))
        with np.load(pm.source(job),allow_pickle=False) as f:
            y=f['POSI']
        i,q=pm.clock(get(job,info['records']),y)
        for mode in ref:
            counts=log['modes'].setdefault(mode,dict(errors=Counter(),far=Counter()))
            for c,dist in cases(base(job,mode,info),arms,i,q,y[1:,3]):
                counts['errors'].update(c)
                if dist>=10.:
                    counts['far'].update(c)
    for mode,b in log['modes'].items():
        for group,c in b.items():
            a=ref[mode][group]
            if (c['count'],c['distance_only'],c['near'])!=(a['count'],a['whole_reachable'],a['whole_all']):
                raise ValueError('Opportunity set changed')
        print(mode,dict(b['errors']),flush=True)
    if src!=signature():
        raise ValueError('Code changed')
    save('bound',log)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
