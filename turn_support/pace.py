"""Counteract latency only when the original screen itself is already correcting."""
import numpy as np
from .turn import heading
from .damped import clip


def proposal(screen,v,z,ref):
    pos=screen[:,0]+1j*screen[:,1]
    lag=z-pos
    trend=np.diff(np.r_[ref,pos])-v
    age,_=heading(v)
    norm=abs(lag)
    i=np.arange(len(v))
    linear=np.maximum(i-1,0)
    carry=trend[linear]
    agree=(lag*trend.conj()).real/np.maximum(norm*abs(trend),1.e-8)
    hold=(lag*carry.conj()).real/np.maximum(norm*abs(carry),1.e-8)
    reset=np.r_[True,screen[1:,2]!=screen[:-1,2]]
    toward=np.clip(agree*2.,0.,1.)*~reset
    confidence=np.clip(hold*2.,0.,1.)*~reset[linear]
    # Invert part of the screen lag using a verified correction velocity.
    amount=np.minimum(.9*norm,1.5*abs(trend))
    forecast=lag/np.maximum(norm,1.e-8)*amount*toward
    # During a recent turn wait for an additional half-second of agreement.
    guarded=forecast*np.where(age<=6,confidence,1.)
    near=lag*np.minimum(.85,2./np.maximum(norm,1.e-8))*toward*confidence
    return dict(resume=forecast,cautious=guarded,momentum=near)


def follow(screen,v,offset,ref):
    pos=complex(ref)
    out=screen.copy()
    drift=0j
    for i,(a,level,u) in enumerate(zip(screen[:,0]+1j*screen[:,1]+offset,screen[:,2],v,strict=True)):
        wanted=a-pos-u
        # Reduce only abrupt changes to avoid lag on a steady correction.
        rate=drift+clip(wanted-drift,.75)
        step=clip(u+rate,1.5)
        pos+=step
        drift=step-u
        out[i]=pos.real,pos.imag,level
    return out


def correction(screen,v,z,ref):
    return {k:follow(screen,v,a,ref) for k,a in proposal(screen,v,z,ref).items()}


if __name__=='__main__':
    from .validate import run,HERE,verify
    verify(HERE/'pace.json',run(correction))
