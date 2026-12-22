"""Post-replay radio-age diagnostics, including negative controls."""
from collections import Counter
import json
import numpy as np
from .records import OUT,pm,get,manifest,load,read

AGE=('before_first','0_to_5','over_5_to_15','over_15_to_30','over_30')


def radio_age(votes):
    """Time since the last processed Wi-Fi callback, even if no match was accepted."""
    j=np.arange(len(votes))
    last=np.maximum.accumulate(np.where(np.isfinite(votes[:,3]),j,-1))
    return np.where(last>=0,np.searchsorted([10,30,60],j-last,side='left')+1,0)


def walk(job,inputs,sig):
    d=get(job,inputs)
    variants={mode:load(job,mode,sig) for mode in pm.MODES}
    with np.load(pm.source(job),allow_pickle=False) as f:
        y=f['POSI']
    i,truth=pm.clock(d,y)
    w=variants['sparse']
    age=radio_age(w['fix'])[i]
    floor=y[1:,3]
    change=y[:-1,3]!=floor
    def success(a):
        q=a['screen'][i]
        level=q[:,2]==floor
        xy=abs(q[:,0]+1j*q[:,1]-truth)<=5.
        return level&xy,level,xy
    sparse,f,h=success(w)
    none=success(variants['none'])[0]
    goal=abs(w['goal'][i]-truth)<=5.
    checks=dict(n=np.ones(len(i),bool),joint=sparse,only_xy=f&~h,only_floor=~f&h,both=~f&~h,
            target_hit_screen_miss=f&~h&goal,sparse_hit_none_miss=sparse&~none,
            none_hit_sparse_miss=none&~sparse,change=change,change_hit=change&sparse)
    return {name:Counter({k:int((mask&flag).sum()) for k,flag in checks.items()})
            for name,mask in [('all',np.ones(len(age),bool))]+[(name,age==j) for j,name in enumerate(AGE)]}


def main():
    inputs=manifest()
    sig=read('timing')
    totals={name:Counter() for name in ('all',*AGE)}
    for job in pm.jobs():
        stats=walk(job,inputs,sig)
        for k,v in stats.items():
            totals[k].update(v)
    if totals['all']['joint']!=575 or sum(totals[k]['n'] for k in AGE)!=691:
        raise ValueError('Missing observations')
    print(json.dumps(totals))
    (OUT/'gaps.json').write_text(json.dumps(totals,indent=2),'utf8')


if __name__=='__main__':
    main()
