"""Diagnostic only. Evaluate asynchronous radio fixes without applying the display floor."""
from collections import Counter
import json
import numpy as np
from threadpoolctl import threadpool_limits
from passage_match import selection as pm
from .transfer_data import observe
from .transfer_fusion import proposals
from .importer import ROOT


def coast(votes,velocity):
    # One vote may be propagated for up to 5s. No actual floor, no destination, no reference times.
    j=np.arange(len(votes))
    old=np.maximum.accumulate(np.where(np.isfinite(votes[:,0]),j,-1))
    k=old.clip(0)
    fresh=(old>=0)&(j-old<=10)
    z=votes[k,1]+1j*votes[k,2]
    motion=np.cumsum(velocity)
    z=z+motion-motion[k]
    return np.where(fresh,z,np.nan+0j),np.where(fresh,votes[k,0],np.nan),fresh


def audit(job):
    d=pm.load(pm.cache(job,'full'))
    view=pm.load(pm.final_file(job,'full'))['screen']
    ev=observe(job,'full',d['start'][0])
    vote,_=proposals(job[0],ev,d['t'])
    estimates={k:coast(m,d['active']) for k,m in vote.items()}
    with np.load(pm.source(job),allow_pickle=False) as f:
        y=f['POSI']
    i,truth=pm.clock(d,y)
    floor=y[1:,3]
    base=view[i]
    right=base[:,2]==floor
    joint=right&(abs(base[:,0]+1j*base[:,1]-truth)<=5.)
    info={}
    for k,(pos,level,fresh) in estimates.items():
        seen=fresh[i]
        ok=level[i]==floor
        m=abs(pos[i]-truth)
        both=ok&(m<=5.)
        info[k]=Counter({name:int(x.sum()) for name,x in dict(
            present=seen, correct_floor=ok, correct3=ok&(m<=3.),correct5=both,
            base_wrong_level=~right,base_wrong_xy_only=right&~joint,
            new_level_correct_when_old_wrong=~right&ok,
            wrong_level_when_old_correct=right&seen&~ok,
            hit_when_old_failed=both&~joint,
            hit_when_wrong_xy_only=right&~joint&both,
            miss_when_old_correct=joint&seen&~both,
            missing_when_old_failed=(~seen)&~joint).items()})
        info[k]['n']=len(i)
    return info


def main():
    totals={}
    for j,job in enumerate(pm.jobs()):
        for k,v in audit(job).items():
            totals.setdefault(k,Counter()).update(v)
        if j%20==0:print('audit',j+1,flush=True)
    for k,t in totals.items():
        if (t['n'],t['base_wrong_level'],t['base_wrong_xy_only'])!=(691,12,51):
            raise ValueError('Incorrect baseline')
        print(k,dict(t))
    (ROOT/'walking-signals.json').write_text(json.dumps(totals,indent=2),'utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
