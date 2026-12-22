"""Causal rigid registration of relative inertial steps to recent radio anchors."""
import numpy as np


def relative(turn,length):
    """Use the gyroscope increments and distance only. Absolute heading is unknown."""
    turn=np.asarray(turn,float)
    length=np.asarray(length,float)
    if (turn.ndim!=1 or length.shape!=turn.shape or np.any(length<0.) or
        not np.isfinite(turn).all() or not np.isfinite(length).all()):
        raise ValueError('Bad relative path')
    return length*np.exp(1j*np.cumsum(turn))


def register(v,z,ok,start,*,seconds=24):
    """Harsh radio outliers are downweighted; use up to 8 s of recent support."""
    v=np.asarray(v,complex)
    z=np.asarray(z,complex)
    ok=np.asarray(ok,bool)
    start=np.asarray(start)
    n=len(v)
    if (not n or v.ndim!=1 or any(q.shape!=v.shape for q in (z,ok,start))
        or not np.isfinite(v).all() or not np.isfinite(z[ok]).all()
        or start.dtype.kind not in 'iu' or np.any(start>np.arange(n)) or np.any(start<0)
        or not isinstance(seconds,int) or not 4<=seconds<=60):
        raise ValueError('Unaligned inputs')
    i=np.arange(n)[:,None]
    delay=np.arange(seconds+1)*2
    j=(i-delay).clip(0)
    eligible=(i-delay>=start[:,None])&ok[j]
    pos=np.where(eligible,z[j],0j)
    cum=np.cumsum(v)
    disp=cum[j]-cum[:,None]
    # Weights vary only with elapsed time, never venue, floor number or track id.
    initial=eligible*np.exp(-delay/25.)
    w=initial
    for scale in (9.,6.,4.,3.,2.5):
        w=w/np.maximum(1.e-10,w.sum(1,keepdims=True))
        cx=(w*disp).sum(1)
        cy=(w*pos).sum(1)
        x=disp-cx[:,None]
        y=pos-cy[:,None]
        cross=(w*y*x.conj()).sum(1)
        var_x=(w*abs(x)**2).sum(1)
        var_y=(w*abs(y)**2).sum(1)
        cohere=abs(cross)/np.maximum(1.e-8,np.sqrt(var_x*var_y))
        rotation=cross/np.maximum(abs(cross),1.e-8)
        residual=abs(y-rotation[:,None]*x)
        w=initial/(1.+(residual/scale)**2)
    good=(eligible[:,:9].any(1))&(w.sum(1)>.12)
    confidence=(np.clip(np.sqrt(var_x)/2.,0.,1.)*np.clip((cohere-.25)/.5,0.,1.)
                *np.clip((eligible.sum(1)-1.)/3.,0.,1.))
    bearing=rotation*confidence
    # Keep a more recent intercept for actual display. Translation and rotation
    # are estimated independently so a turn or grip change need not persist.
    local=w*np.exp(-delay/12.)
    offset=((pos-bearing[:,None]*disp)*local).sum(1)/np.maximum(1.e-10,local.sum(1))
    return np.where(good,offset,0j),good,np.where(good,bearing*v,0j)
