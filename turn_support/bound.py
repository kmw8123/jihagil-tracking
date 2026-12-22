"""Post-replay reachability given the same starting point one or more steps ago."""
import numpy as np
from collections import Counter
from .audit import jobs,MODES,observe,source,clock,heading,HERE,verify


def count(job,d,s,z):
    v=d['active']
    age,_=heading(v)
    g=s[:,0]+1j*s[:,1]
    walk=np.cumsum(v)
    with np.load(source(job),allow_pickle=False) as f:y=f['POSI']
    i,true=clock(d,y)
    floor=s[i,2]==y[1:,3]
    late=floor&(abs(g[i]-true)>5.)&(abs(z[i]-true)<=5.)
    rows={}
    for k in (1,2,4,10):
        j=i-k
        mask=(j>=0)&late
        start=np.maximum(0,j)
        # Retain same displayed floor at marker. Physical speed bound only.
        dest=abs(g[start]-true)
        can=mask&(dest<=5.+1.5*k)
        lead=walk[i]-walk[start]
        prev=abs(z[start]+lead-true)<=5.
        inertial=abs(g[start]+lead-true)<=5.
        rows[str(k)]=Counter(count=int(mask.sum()),reachable=int(can.sum()),
                            prior_target=int((mask&prev).sum()),
                            prior_inertial=int((mask&inertial).sum()),
                            reachable_and_target=int((can&prev).sum()),
                            turn=int((mask&(age[i]<=6)).sum()),
                            turn_reachable=int((can&(age[i]<=6)).sum()))
    return rows


if __name__=='__main__':
    results={}
    for mode in MODES:
        r={}
        for job in jobs():
            for k,c in count(job,*observe(job,mode)).items():r.setdefault(k,Counter()).update(c)
        print(mode,r,flush=True)
        results[mode]=r
    verify(HERE/'bound.json',results)
