"""After scoring, suppress only one proposal at a time with later decisions enabled."""
from collections import Counter
import numpy as np
from graph_walker.dev import previous
from horizon_policy import policy
from map_filter.evaluate import require


def launches(flags):
    left=0
    starts=[]
    for i,flag in enumerate(flags):
        if not flag:
            left=0
        elif left:
            left-=1
        else:
            starts.append(i)
            left=policy.H-1
    return starts


def compare(paths,record,values,speed,chosen,base,actual,truth):
    frames,shadow,_=record
    t,_,yaw,_,_=values
    shown,flags,stats=actual
    queue=launches(flags)
    require(len(queue)==stats['starts'],'Start reconstruction')
    times=truth.time[truth.use]
    j=previous(t,times)
    valid=(j>=0)&(times-t[j]<.25+1.e-9)
    def success(x):
        d=np.linalg.norm(x[j]-truth.points[truth.use],axis=1)
        return valid & (d<=5.)
    original,now=success(base[0]),success(shown)
    lost=original&~now
    saved=~original&now
    restored=np.zeros(len(j),int)
    erased=restored.copy()
    late=restored.copy()
    counts=Counter(walks=1,removed=len(queue),observedLoss=int(lost.sum()),observedGain=int(saved.sum()))
    for i in queue:
        edited=chosen.copy()
        edited[i]=(None,0.)
        result,applied,_=policy.replay(paths,frames,shadow,edited,yaw,speed,'positive')
        require(np.array_equal(result[:i],shown[:i],equal_nan=True),'Future changed the past')
        other=success(result)
        restored+=lost&other
        erased+=saved&~other
        late+=lost&other&(j>=i+policy.H)
        counts.update(anyBenefit=int(bool((lost&other).any())),anyHarm=int(bool((saved&~other).any())),
                      redecisions=int(not np.array_equal(applied[i+policy.H:],flags[i+policy.H:])))
    counts.update(restored=int(sum(restored>0)),lostGain=int(sum(erased>0)),lateRestored=int(sum(late>0)),
                  multiple=int(sum(restored>1)),unresolved=int(sum(lost&(restored==0))))
    return counts
