"""Only frozen display and targets enter diagnostics. Markers are for evaluation."""
from pathlib import Path
from collections import Counter
import numpy as np
from route_vote.audit import source,clock
from route_lattice.validate import load,trial,cache,output,jobs,MODES,verify,ROOT,checksum
from route_lattice.joint import mix
from .turn import heading

HERE=Path(__file__).parent


def observe(job,mode):
    d=load(cache(job,mode))
    s=load(trial(job,mode,'final'))['ramp_floor' if mode=='full' else 'ramp']
    z=mix(d,load(output(job,mode)))['ramp']
    return d,s,z


def cases(age):
    return dict(all=np.ones(len(age),bool),turn=age<=6,after=(age>6)&(age<=20),
                rest=(age>20),now=age==0)


def examine(job,d,s,z):
    v=d['active']
    age,direction=heading(v)
    g=s[:,0]+1j*s[:,1]
    diff=z-g
    cum=np.cumsum(v)
    now=np.arange(len(v))
    j=(now-2).clip(0)
    close=abs(z-z[j]-cum+cum[j])<2.
    agrees=(diff*direction.conj()).real>.5*abs(diff)*abs(direction)
    # Open score markers only after computing all diagnostic features.
    with np.load(source(job),allow_pickle=False) as f:y=f['POSI']
    i,true=clock(d,y)
    floor=s[i,2]==y[1:,3]
    e=abs(g[i]-true)
    h=abs(z[i]-true)
    pass5=floor&(e<=5.)
    goal=floor&(h<=5.)
    late=~pass5&goal
    early=pass5&~goal
    flags=dict(pass5=pass5,pass3=floor&(e<=3.),floor=floor,xy_only=floor&(e>5.),
         floor_only=~floor&(e<=5.),both=~floor&(e>5.),target=goal,
         late=late,early=early,late_agree=late&agrees[i],early_agree=early&agrees[i],
         late_close=late&close[i],early_close=early&close[i],miss=(e>5.)&floor&~goal,
         partial=floor&(abs(g[i]+.5*diff[i]-true)<=5.))
    return {k:Counter(n=int(sel.sum()),**{p:int((sel&flag).sum()) for p,flag in flags.items()})
            for k,sel in cases(age[i]).items()}


def audit():
    out={}
    for mode in MODES:
        totals={}
        for job in jobs():
            for k,r in examine(job,*observe(job,mode)).items():totals.setdefault(k,Counter()).update(r)
        out[mode]=totals
        for k,q in totals.items():
            print(mode,k,*[q[s] for s in ('n','pass5','xy_only','miss','target','late','early',
              'late_agree','early_agree','late_close','early_close','partial')],flush=True)
    return out


if __name__=='__main__':
    verify(HERE/'audit.json',audit())
