"""An observation-only switch. The decision is never given a replay mode."""
import numpy as np
from . import follow,passages,pool


def gaps(raw):
    # Fixes without a resolved location still count as RF arrivals (confidence zero).
    # Entirely empty ticks carry a NaN in the last column.
    heard=np.isfinite(raw[:,3])
    t=np.arange(len(heard))
    last=np.maximum.accumulate(np.where(heard,t,-1))
    return t-last>24


def candidates(d,dist,t):
    # Dense-only policy exactly as in passages.choose, without unused model inference.
    if not len(t):
        return None
    z,w=passages.peaks(dist['z'],dist['w'])
    compact=dict(d,m=z,weight=w)
    rows=[]
    for start in range(0,len(t),128):
        i=t[start:start+128]
        p,g,ok=passages.generate(compact,dist,i)
        s=np.c_[p,d['anchor'][i]]
        gain=np.c_[g,np.zeros(len(i),complex)]
        trust,valid=passages.support(passages.context(d,dist,i),s,gain)
        rows.append(dict(z=p,g=g,ok=ok&valid[:,:-1],route=trust,session=trust,usable=d['ok'][i]))
    return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}


def observations(w):
    screen=w['screen']
    f=screen[:,2]
    ok=(f==w['level'])&~w['take']&np.isfinite(screen).all(1)
    t=np.arange(len(f))
    start=np.maximum.accumulate(np.where(np.r_[True,(f[1:]!=f[:-1])|~ok[1:]|~ok[:-1]],t,0))
    return dict(move=np.cumsum(w['active']),dist=np.cumsum(abs(w['active'])),ok=ok,start=start,
                anchor=np.where(ok,screen[:,0]+1j*screen[:,1],0j),
                fix=np.zeros(len(t),complex),q=np.zeros(len(t)))


class Switch:
    def __init__(self):
        self.controller=follow.Follow()
        self.last=False
        self.age=0

    def step(self,s,v,usable,arrived,primary,auxiliary):
        self.age=0 if arrived else self.age+1
        offline=self.age>24
        if self.last!=offline:
            self.controller.reset()
        self.last=offline
        ready,z,gain=auxiliary if offline else primary
        # An RF-assisted target is relinquished as soon as its score falls.
        if self.controller.locked and not offline and not ready:
            self.controller.reset()
        return self.controller.step(s,v,usable,ready,z,gain)


def routed(w,p,t,b):
    d=follow.decision(p,'single')
    parts=[d[k] for k in ('select','z','gain')]
    mask=gaps(w['fix'])
    np.testing.assert_array_equal(np.flatnonzero(mask),t)
    aux=[np.zeros_like(v) for v in parts]
    if b is not None:
        chosen=follow.decision(b,'pool')
        for a,k in zip(aux,('select','z','gain')):
            a[t]=chosen[k]
    controller=Switch()
    rows=[controller.step(*args) for args in zip(w['screen'],w['active'],p['usable'],
                         np.isfinite(w['fix'][:,3]),zip(*parts),zip(*aux),strict=True)]
    out,accept,active=(np.asarray(a) for a in zip(*rows))
    return out,mask,active
