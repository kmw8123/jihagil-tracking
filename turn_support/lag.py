"""Retain causal walking direction when the display has not yet reached a stable target."""
import numpy as np
from .turn import heading

KEYS=('stable','ahead','bend','turn')


def fields(screen,v,z):
    n=len(screen)
    if not n or screen.shape!=(n,3) or np.shape(v)!=(n,) or np.shape(z)!=(n,):
        raise ValueError('Half-second stream mismatch')
    if not np.isfinite(z).all() or not np.isfinite(screen).all():
        raise ValueError('Finite display and target required')
    age,vector=heading(v)
    pos=screen[:,0]+1j*screen[:,1]
    rem=z-pos
    i=np.arange(n)
    j=np.maximum(i-2,0)
    level=screen[:,2]
    onset=np.maximum.accumulate(np.where(np.r_[True,level[1:]!=level[:-1]],i,0))
    # Estimate travel-independent target motion over 1 s. Suppress isolated jumps.
    location=z-np.cumsum(v)
    stable=np.clip((4.-abs(location-location[j]))/3.,0.,1.)*(i-onset>=2)
    near=np.clip((16.-age)/10.,0.,1.)
    def lead(direction):
        forward=(direction.conj()*rem).real/np.maximum(abs(rem)*abs(direction),1.e-8)
        return np.clip(2.*forward,0.,1.)*np.clip(abs(direction)/.6,0.,1.)
    front=lead(vector)
    before=vector[np.maximum(i-3,0)]
    bend=np.maximum(front,near*lead(before))
    residual=rem*np.minimum(.8,2.5/np.maximum(abs(rem),1.e-8))
    return dict(stable=stable*residual,ahead=front*stable*residual,
                bend=bend*stable*residual,turn=near*stable*residual)


def overlay(screen,offset,ref):
    """Limit visible motion at 2 Hz; damp fast release to prevent abrupt returns."""
    out=screen.copy()
    shift=0j
    pos=complex(ref)
    for i,(z,d) in enumerate(zip(screen[:,0]+1j*screen[:,1],offset,strict=True)):
        if i and screen[i,2]!=screen[i-1,2]:shift=0j
        shift=.35*shift+.65*d
        distance=z+shift-pos
        pos+=distance*min(1.,1.5/max(abs(distance),1.e-8))
        out[i,:2]=(pos.real,pos.imag)
    return out


def apply(screen,v,z,ref):
    return {k:overlay(screen,delta,ref) for k,delta in fields(screen,v,z).items()}
