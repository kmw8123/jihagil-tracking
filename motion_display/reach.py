"""Post-hoc diagnostic. How much lag can a speed-limited final correction repair?"""
from collections import Counter
import numpy as np
from .validate import (jobs,cache,trial,output,load,MODES,HERE,source,clock,mix,reference_name,
                       verify,checksum)


def one(job,mode):
    if job not in jobs() or mode not in MODES:raise ValueError('Existing development tracks only')
    d=load(cache(job,mode))
    q=load(output(job,mode))
    z=mix(d,q)['ramp']
    base=load(trial(job,mode,'final'))[reference_name(mode)]
    pos=base[:,0]+1j*base[:,1]
    # Retrospective counting only. No release policy imports this file.
    with np.load(source(job),allow_pickle=False) as f:y=f['POSI']
    i,truth=clock(d,y)
    correct_floor=base[i,2]==y[1:,3]
    missed=correct_floor&(abs(pos[i]-truth)>5.)
    goal=abs(z[i]-truth)<=5.
    late=missed&goal
    out=Counter(late=int(late.sum()),bad_target=int((missed&~goal).sum()))
    for lag in (1,2,4,8):
        j=i-lag
        enough=j>=0
        known=late&enough&np.isfinite(pos[j.clip(0)])
        # Even knowing the true marker now, a speed-limited follower must have
        # left the old display earlier if farther than the reachable radius.
        unreachable=abs(pos[j.clip(0)]-truth)>5.+1.5*lag
        out[str(lag)+'_known']=int(known.sum())
        out[str(lag)+'_impossible']=int((known&unreachable).sum())
    return out


if __name__=='__main__':
    verify(HERE/'reach_lock.json',{k:checksum(HERE/k) for k in ('reach.py','lock.json','second.json')})
    report={}
    for m in MODES:
        count=Counter()
        for job in jobs():count.update(one(job,m))
        report[m]=dict(count)
        print(m,report[m],flush=True)
    verify(HERE/'reach.json',report)
