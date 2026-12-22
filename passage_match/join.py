"""Fuse the trained trajectory survey with measured signal coverage and display stability."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from collections import Counter
from .validate import (jobs,cache,output,load,save,MODES,corrected,mix,source,clock,score,returns,
                       HERE,ROOT,verify,checksum,summary,original,goal,prediction)
from .recover_eval import audit
from .recovery import CatchUp
from motion_display.gentle import Gentle
from motion_display.screen import Follow,confidence
from gap_control.adaptive import Navigator

OPTIONS=('auto','steady','along','both')


def target(d,z,q):
    near=goal(d,z,q,6.)
    wide=goal(d,z,q,12.)
    n=np.arange(1,len(z)+1)
    c=np.cumsum(np.r_[0,d['radio'].astype(int)])
    weak=2*(c[n]-c[(n-24).clip(0)])<np.minimum(n,24)
    return np.where(weak,wide,near)


class Joint:
    def __init__(self,t0,ref,pressure,choices=OPTIONS):
        self.core=Navigator(t0,ref,pressure,'selective')
        self.smooth=Follow(t0,ref,'momentum')
        self.walk=Gentle(t0,ref,'along')
        self.recovery=CatchUp(ref,'recover')
        self.choices=choices

    def step(self,t,level,v,fix,radio,take,loc,w,matched,mass):
        prior=self.core.step(t,level,v,fix,radio)
        base=complex(*prior[:2])
        hit,here=confidence(fix,base,loc,w)
        skip=take or self.core.rejected
        rows={'auto':prior}
        params=t,level,v,fix,base,skip,hit,here
        if 'steady' in self.choices or 'both' in self.choices:
            soft=self.smooth.step(*params)
            rows['steady']=np.array([soft.real,soft.imag,prior[2]])
        if 'along' in self.choices:
            pos=self.walk.step(*params)
            rows['along']=np.array([pos.real,pos.imag,prior[2]])
        if 'both' in self.choices:
            top,old=confidence(fix,base,matched,mass)
            strong=hit>=.5 and top>=.5 and hit>here+.2 and top>old+.2
            p=self.recovery.step(level,v,fix,soft,hit,here,skip or not strong)
            rows['both']=np.array([p.real,p.imag,prior[2]])
        return {k:rows[k] for k in self.choices}


def output_path(job,mode):
    p=prediction(job,mode,'dense')
    return p.with_name(p.stem+'-joined.npz')


def one(job):
    inputs={}
    for mode in MODES:
        d=load(cache(job,mode))
        q=load(output(job,mode))
        obs=load(prediction(job,mode,'dense'))
        z=mix(d,q)['ramp']
        fix=target(d,z,obs)
        joint=Joint(d['start'][0],d['ref'].item(),bool(d['pressure']))
        level=np.where(np.isfinite(d['prior']).all(1),d['prior'][:,2],np.nan)
        rows=[joint.step(*arg) for arg in zip(d['t'],level,d['active'],fix,d['radio'],d['take'],
               q['z'],q['w'],obs['z'],obs['w'],strict=True)]
        views={k:np.stack([r[k] for r in rows]) for k in OPTIONS}
        if mode=='full':views={k:corrected(job,d,v) for k,v in views.items()}
        save(output_path(job,mode),target=fix,**views)
        inputs[mode]=d,z,dict(prior=original(job,mode),**views)
    with np.load(source(job),allow_pickle=False) as f:y=f['POSI']
    return {m:(score(job,d,v),audit(d,z,v,y),{k:Counter(returns(p[:,2])) for k,p in v.items()})
            for m,(d,z,v) in inputs.items()}


def lock():
    return {k:checksum(ROOT/k) for k in ('passage_match/join.py','passage_match/JOIN.md',
         'passage_match/recovery_lock.json','passage_match/recovery.json','passage_match/validation.json',
         'passage_match/validation_lock.json','motion_display/gentle.py','motion_display/second.json')}


if __name__=='__main__':
    verify(HERE/'join_lock.json',lock())
    with ProcessPoolExecutor(max_workers=3) as pool:rows=list(pool.map(one,jobs()))
    verify(HERE/'joint.json',summary(rows))
