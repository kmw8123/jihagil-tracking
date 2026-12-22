"""When the display is far behind a persistent fix, re-localize along a bounded arc."""
import numpy as np
from motion_display.screen import Follow,confidence

OPTIONS=('momentum','strict','recover','support')


def clip(x,r):
    return x*min(1.,r/max(1.e-10,abs(x)))


class CatchUp:
    """Keep normal walking speed. Faster corrections are explicit re-localizations only."""
    def __init__(self,ref,policy):
        if policy not in OPTIONS:raise ValueError('Unknown display policy')
        self.policy=policy
        self.xy=complex(ref)
        self.level=None
        self.last=None
        self.live=False
        self.streak=0
        self.shift=0j

    def step(self,level,v,z,base,support,local,blocked):
        if not np.isfinite(v) or not np.isfinite(support) or not np.isfinite(local):
            raise ValueError('Non-finite observation')
        if not np.isfinite(level) or level!=self.level:
            self.level=level
            self.last=None
            self.live=False
            self.streak=0
            self.shift=0j
        if not np.isfinite(level):return complex(np.nan,np.nan)
        if not np.isfinite(z) or not np.isfinite(base):raise ValueError('Non-finite fix')
        residual=abs(z-(self.last+v)) if self.last is not None else np.inf
        self.last=z
        err=z-base
        trusted=support>=.45 and support>local+.1
        if self.policy=='support':
            blocked=blocked and not trusted
        self.streak=self.streak+1 if not blocked and residual<3.5 else 0
        if self.live and (blocked or abs(err)<1. or residual>5.):self.live=False
        if abs(err)>4. and (self.streak>=2 or (self.streak>=1 and trusted)):self.live=True
        if self.policy=='momentum':self.live=False
        aim=clip(.8*err,12.) if self.live else 0j
        cap=1.5 if self.policy=='strict' or not self.live else 2.25
        # Preserve an acquired offset until the original display catches up.
        if self.live:self.shift=aim
        else:self.shift-=clip(self.shift,1.)
        self.xy+=clip(base+self.shift-self.xy,cap)
        self.shift=self.xy-base
        return self.xy


def stream(d,q,z,policies=OPTIONS):
    from gap_control.adaptive import Navigator
    init=d['start'][0],d['ref'].item()
    nav=Navigator(*init,bool(d['pressure']),'selective')
    smoother=Follow(*init,'momentum')
    devices={key:CatchUp(init[1],key) for key in policies}
    level=np.where(np.isfinite(d['prior']).all(1),d['prior'][:,2],np.nan)
    steps=zip(d['t'],level,d['active'],z,d['radio'],q['z'],q['w'],d['take'],strict=True)
    for t,f,v,a,wifi,loc,w,take in steps:
        b=nav.step(t,f,v,a,wifi)
        base=complex(*b[:2])
        mass,here=confidence(a,base,loc,w)
        blocked=nav.rejected or take
        soft=smoother.step(t,f,v,a,base,blocked,mass,here)
        result={'prior':b}
        for k,device in devices.items():
            xy=device.step(f,v,a,soft,mass,here,blocked)
            result[k]=np.array([xy.real,xy.imag,b[2]])
        yield result


def screens(d,q,z,policies=OPTIONS):
    rows=list(stream(d,q,z,policies))
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]}
