"""Post-replay place diagnostics. Inputs are never used for predictions."""
import numpy as np
from collections import Counter
from signal_sequence.early import before


def tally(group,arms,d,s,v,i,z,f,table):
    ok=table['baseline'][:,1].astype(bool)
    same=s[i,2]==f
    u=v.cumsum()
    start=before(s[:,2])
    for key,bank in arms.items():
        goal=d[key+'_goal']
        high=d[key+'_conf']
        correct=(abs(goal[i]-z)<=5.)&(high[i]>0)&same
        near=(abs(bank['z'][i]-z[:,None])<=5.)&bank['valid'][i]&same[:,None]
        for kind,subset in [('hit',ok),('horizontal',~ok&same),('floor',~same)]:
            a=group.setdefault(key,{}).setdefault(kind,Counter())
            count=lambda x:int(np.sum(subset&x))
            actual=table[key][:,1].astype(bool)
            a.update(total=int(subset.sum()),covered=count(near.any(1)),top=count(correct),
                     confident=count(high[i]>=.60),strong=count(correct&(high[i]>=.60)),
                     now=count(d[key+'_now'][i]),history=count(d[key+'_history'][i]),
                     requested=count(d[key+'_trust'][i]),final=count(actual))
            for lag in (2,4):
                t=i-lag*2
                allowed=t>=start[i]
                t=t.clip(0)
                close=allowed&same&(abs(goal[t]+u[i]-u[t]-z)<=5.)&(high[t]>0)
                a['top_'+str(lag)]+=count(close)
                a['strong_'+str(lag)]+=count(close&(high[t]>=.60))
