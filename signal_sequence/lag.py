"""Counterfactual display cost. Do not use the instantaneous jumps in navigation."""
from collections import Counter
import json
import numpy as np
from threadpoolctl import threadpool_limits
from . import control as c,prepare as p,evaluate as e,predict


def uncapped(s,v,d):
    # Preserve all the original blend/hold settings except maximum motion per tick.
    base=s[:,0]+1j*s[:,1]
    actual=np.zeros(len(s),complex)
    wanted=0j
    left=0
    for i,z in enumerate(base):
        if not i or s[i,2]!=s[i-1,2]:
            left=0
        elif d['trust'][i]:
            left=4
            wanted=d['goal'][i]
        elif left:
            wanted+=v[i]
        actual[i]=z
        if left:
            actual[i]+=.7*c.cap(wanted-z,8.)*min(1.,left/2.)
            left-=1
    return actual


def audit(s,views,d,raw,i,truth,y):
    z=s[:,0]+1j*s[:,1]
    f=s[:,2]
    current=views['consensus']
    rendered=current[:,0]+1j*current[:,1]
    direct=np.where(d['trust'],d['goal'],z)
    good=(f[i]==y[1:,3])
    table=dict(baseline=np.c_[np.zeros(len(i)),good&(abs(z[i]-truth)<=5.),good])
    tags=e.previous_cases(s,i,truth,table)
    results={}
    for k in set(tags):
        t=tags==k
        q=t&good
        def n(a):
            return int((a&q).sum())
        chosen=d['trust'][i]&(abs(d['goal'][i]-truth)<=5.)
        rendered_ok=abs(rendered[i]-truth)<=5.
        uncapped_ok=abs(raw[i]-truth)<=5.
        flags=Counter(marks=int(t.sum()),requested_near=n(chosen),direct=n(abs(direct[i]-truth)<=5.),
            blend=n(uncapped_ok),display=n(rendered_ok),lost_to_cap=n(uncapped_ok&~rendered_ok),
            helped_by_cap=n(~uncapped_ok&rendered_ok),blend_short=n(chosen&~uncapped_ok))
        for delay in (1,3,5):
            j=i-2*delay
            eligible=(j>=d['start'][i])
            j=j.clip(0)
            # Retrospective reachability bound from the original display, with perfect knowledge.
            flags['reachable_'+str(delay)]=n(eligible&(abs(z[j]-truth)<=5.+3*delay))
        results[str(k)]=flags
    return results


def main():
    meta=predict.ready()
    files=p.c.load('control')
    totals={}
    for job in p.pm.jobs():
        w=p.c.inputs(job,files['files'])
        s=w['fast']
        v=w['v'][p.c.MODES.index('fast')]
        r=e.stream(meta,job,'fast')
        views,d=c.solve(s,v,r)
        raw=uncapped(s,v,d)
        # Reapplying the original speed cap must reproduce every rendered location.
        pos=raw[0]
        out=[]
        for z in raw:
            pos+=c.cap(z-pos,1.5)
            out.append(pos)
        np.testing.assert_allclose(out,views['consensus'][:,0]+1j*views['consensus'][:,1],atol=1.e-7,rtol=0)
        d['start']=np.maximum.accumulate(np.where(np.r_[True,np.diff(s[:,2])!=0],np.arange(len(s)),0))
        with np.load(p.pm.source(job),allow_pickle=False) as f:
            y=f['POSI']
        i,truth=p.pm.clock(w,y)
        for k,row in audit(s,views,d,raw,i,truth,y).items():
            totals.setdefault(k,Counter()).update(row)
    print(totals)
    result=dict(source=p.hashfile(p.HERE/'lag.py'),base=e.version(),groups=totals)
    (p.HERE/'lag.json').write_text(json.dumps(result,indent=2,sort_keys=True)+'\n','utf8',newline='\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
