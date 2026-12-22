"""Rate-limit residual velocity in the inertial frame to suppress snap-back."""
import numpy as np


def clip(x,limit):
    return x*min(1.,limit/max(abs(x),1.e-9))


class Rate:
    def __init__(self,ref):
        if not np.isfinite(ref):raise ValueError('Invalid origin')
        self.position=complex(ref)
        self.drift=0j

    def step(self,level,goal,v):
        # One half-second: preserve the IMU component and damp the change
        # in screen displacement due to the position update.
        wanted=goal-self.position-v
        rate=self.drift+clip(.8*(wanted-self.drift),.6)
        change=clip(v+rate,1.5)
        self.position+=change
        self.drift=change-v
        return self.position.real,self.position.imag,level


def follow(screen,v,offset,ref):
    rate=Rate(ref)
    goal=screen[:,0]+1j*screen[:,1]+offset
    return np.array([rate.step(*row) for row in zip(screen[:,2],goal,v,strict=True)])


def correction(screen,v,z,ref):
    from .lag import fields
    from .turn import heading
    e=fields(screen,v,z)
    age,_=heading(v)
    pos=screen[:,0]+1j*screen[:,1]
    rem=z-pos
    i=np.arange(len(v));j=np.maximum(i-1,0)
    continuity=np.clip((5.-abs(z-z[j]-v))/3.,0.,1.)
    fresh=np.r_[True,np.diff(screen[:,2])!=0]
    continuity[fresh]=0.
    # Default to the previous controller on large contradictions. A recent
    # turn shortens the trust horizon to the current half-second only.
    direct=rem*np.minimum(.9,3./np.maximum(abs(rem),1.e-8))
    active=np.where(age<=6,continuity*direct,e['stable'])
    result=dict(damping=np.zeros_like(v),ahead=e['ahead'],turn=active,
                local=continuity*direct)
    return {k:follow(screen,v,a,ref) for k,a in result.items()}


if __name__=='__main__':
    from .validate import run,HERE,verify
    verify(HERE/'damped.json',run(correction))
