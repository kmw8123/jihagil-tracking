"""Differentiable display dynamics. Positions and gradients are east + i*north."""
import math
import numpy as np
from . import check

RATE=.34
ADJUST=.45
LIMIT=1.5


def clip(z,radius):
    length=abs(z)
    return z if length<=radius else z*(radius/length)


def transpose(z,g,radius):
    # Pull a vector back through Euclidean projection onto a disk.
    length=abs(z)
    if length<=radius:
        return g
    unit=z/length
    radial=g.real*unit.real+g.imag*unit.imag
    return (g-unit*radial)*(radius/length)


def scan(base,reset,offset,remember=True,tape=False):
    check(base.shape==reset.shape==offset.shape and np.isfinite(offset).all(),
          'Alignment or correction')
    n=len(base)
    out=[complex(float('nan'),0.)]*n
    history=[]
    last=None
    error=0j
    for i,(b,clear,o) in enumerate(zip(base.tolist(),reset.tolist(),offset.tolist(),strict=True)):
        if not math.isfinite(b.real) or not math.isfinite(b.imag):
            error=0j
            continue
        carry=remember and not clear and last is not None and i==last+1
        if carry:
            correction=RATE*(o-error)
            aim=b+error+clip(correction,ADJUST)
        else:
            correction=0j
            aim=b if clear or last is None or i!=last+1 else b+o
        if last is None:
            y=b
        else:
            radius=LIMIT*(i-last)
            step=aim-out[last]
            y=aim if abs(step)<=radius else out[last]+clip(step,radius)
            if tape:
                check(remember,'A training tape needs recurrent dynamics')
                history.append((i,carry,step,correction,radius))
        error=y-b
        last=i
        out[i]=y
    return np.asarray(out),history


def backward(history,adjoint):
    # Propagate all later errors, including through the recovery speed cap.
    carry=0j
    g=adjoint.tolist()
    result=[0j]*len(g)
    for i,linked,step,correction,radius in reversed(history):
        total=g[i]+carry
        desired=transpose(step,total,radius)
        if linked:
            result[i]=RATE*transpose(correction,desired,ADJUST)
            carry=total-result[i]
        else:
            carry=total-desired
    return np.asarray(result)
