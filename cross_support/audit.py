"""Retrospective labels never reach the policy. No per-walk artifacts are saved."""
from collections import Counter
import numpy as np
from signal_sequence.early import before
from wall_field.diagnose import window


def count(summary,table,d,s,v,i,z,truth):
    x=s[:,0]+1j*s[:,1]
    u=v.cumsum()
    edge=before(s[:,2])
    for j,(t,e,f) in enumerate(zip(i,z,truth,strict=True)):
        if s[t,2]!=f or abs(x[t]-e)<=5.:
            continue
        summary['cases']+=1
        summary['previous_hit']+=int(j==0 or table['baseline'][j-1,1])
        summary['changed_floor']+=int(table['baseline'][j,4])
        k=np.arange(max(t-120,edge[t]),t+1)
        # A backward IMU extrapolation from the marker, only for error diagnosis.
        projected=e+u[k]-u[t]
        prior=np.flatnonzero(abs(x[k]-projected)<=5.)
        if len(prior):
            end=k[prior[-1]]
            summary['prior']+=1
            summary['prior_within_5s']+=int(t-end<=10)
            summary['prior_over_16s']+=int(t-end>32)
        aligned=(k%2==0)
        a=(abs(d['goal'][k]-projected)<=5.)&(d['conf'][k]>=.6)
        b=(abs(d['route'][k]-projected)<=5.)&(d['quality'][k]>=.6)
        windows={'current':k==t,'recent':aligned&(k>=t-10),'old':aligned&(k<t-32)}
        if len(prior):
            windows.update(before=aligned&(k<=end)&(k>end-10),after=aligned&(k>end)&(k<=end+10))
        for key,subset in windows.items():
            for kind,ok in [('landmark',a),('alignment',b),('either',a|b),('both',a&b)]:
                n=int(ok[subset].sum())
                summary[key+'_'+kind]+=int(n>0)
                summary[key+'_'+kind+'_twice']+=int(n>=2)


def cohort(old,s,v,i,z,truth,table,d,total):
    base=old[:,0]+1j*old[:,1]
    for j,(t,e,f) in enumerate(zip(i,z,truth,strict=True)):
        if old[t,2]!=f or abs(base[t]-e)<=5.:
            continue
        if window((abs(base-e)<=5.)&(old[:,2]==f),t,10)!='neither':
            continue
        one=Counter(original=1)
        count(one,{k:a[j:j+1] for k,a in table.items()},d,s,v,i[j:j+1],z[j:j+1],truth[j:j+1])
        one['previous_hit']=int(j==0 or table['baseline'][j-1,1])
        one['truncated']=int(t<10 or t+10>=len(base))
        for k,r in table.items():
            one[k+'_hits']=int(r[j,1])
        total.update(one)
