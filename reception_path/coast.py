"""Causal mixtures of inertial continuations. Units are metres and 0.5 s ticks."""
import numpy as np

HISTORY=(8,24,60)
WIDTH=1+len(HISTORY)*11


def az(a,b):
    return (a*b.conj()).real/np.maximum(.01,abs(a)*abs(b))


def limit(a,d):
    return a*np.minimum(1.,d/np.maximum(1e-8,abs(a)))


def design(view,v,rx):
    n=len(v)
    if (view.shape!=(n,3) or n==0 or v.shape!=(n,) or rx.shape!=(n,) or rx.dtype!=bool
        or not np.isfinite(v).all()):
        raise ValueError('Broken stream')
    valid=np.isfinite(view).all(1)
    if not (valid|np.isnan(view).all(1)).all():
        raise ValueError('Partial position')
    k=np.arange(n)
    reset=rx|~valid|np.r_[True,np.diff(view[:,2])!=0.]
    # Absent screens and the first available screen following them both reset.
    view=np.where(valid[:,None],view,0.)
    last=np.maximum.accumulate(np.where(reset,k,0))
    z=view[:,0]+1j*view[:,1]
    u=np.cumsum(v)
    du=np.cumsum(abs(v))
    dz=np.cumsum(np.r_[0.,abs(np.diff(z))])
    values=[np.ones(n)]
    proposals=[np.zeros(n,complex)]
    for lag in HISTORY:
        j=np.maximum(last,k-lag)
        delta=z[k]-z[j]
        step=u[k]-u[j]
        gap=step-delta
        length=du[k]-du[j]
        display=dz[k]-dz[j]
        recent=u[k]-u[np.maximum(j,k-4)]
        values.extend(((k-j)/lag,abs(gap)/5,abs(step)/lag,abs(delta)/lag,
                       (length-display)/5,az(step,delta),az(step,recent),
                       abs(step)/np.maximum(length,.01),abs(delta)/np.maximum(display,.01),
                       az(gap,step),az(gap,recent)))
        proposals.append(np.where(k-last>=4,limit(gap,5.),0j))
    x=np.column_stack(values).clip(-3,3)
    return x,np.column_stack(proposals),k-last


def weights(x,beta):
    if beta.shape!=(WIDTH,3) or not np.isfinite(beta).all():
        raise ValueError('Mixture coefficients')
    score=np.column_stack([np.zeros(len(x)),x@beta-2.])
    p=np.exp(score-score.max(1,keepdims=True))
    return p/p.sum(1,keepdims=True)


def offset(x,a,beta):
    return np.sum(weights(x,beta)*a,axis=1)


def run(view,v,rx,beta):
    x,a,age=design(view,v,rx)
    shift=offset(x,a,beta)
    z=view[:,0]+1j*view[:,1]
    out=view.copy()
    correction=0j
    screen=None
    for i,(base,target) in enumerate(zip(z,shift,strict=True)):
        if not np.isfinite(base):
            screen=None
            correction=0j
            continue
        if screen is None:
            screen=base
        # Never transfer a correction between floors. Ease out after a radio reset.
        if i and view[i-1,2]!=view[i,2]:
            correction=0j
        correction+=limit(.45*(target-correction),.5)
        screen+=limit(base+correction-screen,1.5)
        out[i,:2]=screen.real,screen.imag
    return out
