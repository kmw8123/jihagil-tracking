"""Causal horizontal discrepancy features in the local frame of motion."""
import numpy as np


LAGS=(2,4,8,16,32)
LIMIT=1.5


def point(a):
    return a[:,0]+1j*a[:,1]


def state(s,view,step):
    n=len(step)
    if n<1 or step.shape!=(n,) or s.shape!=(n,3) or view.shape!=s.shape:
        raise ValueError('Invalid position or velocity')
    valid=np.isfinite(s).all(1)&np.isfinite(view).all(1)&(view[:,2]==s[:,2])&np.isfinite(step)
    reset=np.r_[True,~valid[1:]|~valid[:-1]|(view[1:,2]!=view[:-1,2])]
    return valid,np.maximum.accumulate(np.where(reset,np.arange(n),0))


def features(s,view,v,z,q,radio):
    valid,start=state(s,view,v)
    n=len(v)
    if z.shape!=((n+1)//2,8) or q.shape!=z.shape:
        raise ValueError('Invalid proposal batch')
    i=np.arange(n)
    speed=np.where(valid,v,0j)
    u=np.cumsum(speed,dtype=complex)
    length=np.cumsum(abs(speed))
    raw=np.where(valid,point(s),0j)
    shown=np.where(valid,point(view),0j)
    base=np.maximum(i-8,start)
    axis=u-u[base]
    axis=np.where(abs(axis)>.5,axis,shown-shown[base])
    eligible=valid&(i-start>=2)&(abs(axis)>.25)
    heading=axis/np.maximum(abs(axis),.25)
    columns=[]
    parity=[]

    def number(a):
        columns.append(a)
        parity.append(1)

    def vector(a):
        t=a*heading.conj()
        number(t.real)
        columns.append(t.imag)
        parity.append(-1)

    number(np.full(n,float(radio)))
    number(np.minimum(i-start,40)*.5)
    vector(raw-shown)
    vector(speed)
    for lag in LAGS:
        j=np.maximum(i-lag,start)
        dv=u-u[j]
        ds=shown-shown[j]
        dp=raw-raw[j]
        distance=length-length[j]
        number((i-j)/lag)
        number(distance)
        number(abs(dv)/np.maximum(.01,distance))
        number(abs(ds)-abs(dv))
        number(abs(dp)-abs(dv))
        vector(dv)
        vector(ds-dv)
        vector(dp-dv)
    # Only candidates from the same uninterrupted floor are transported.
    for lag in (0,2,5):
        j=i//2-lag
        k=np.maximum(0,j)
        usable=(2*j>=start)&valid
        ok=usable[:,None]&np.isfinite(z[k])&np.isfinite(q[k])&(q[k]>0)
        weight=np.where(ok,np.clip(q[k],0,1),0.)
        delta=np.where(ok,z[k]+(u-shown-u[2*k])[:,None],0j)
        w=weight**2
        w/=np.maximum(1.e-8,w.sum(1,keepdims=True))
        mean=(delta*w).sum(1)
        best=np.argmax(weight,axis=1)
        number(weight.max(1))
        number((w*abs(delta-mean[:,None])).sum(1))
        number(weight.sum(1))
        vector(mean)
        vector(delta[i,best])
    x=np.column_stack(columns)
    x[~eligible]=0.
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite feature')
    return x,np.array(parity,dtype=float),heading,eligible,start


def bound(z,radius):
    m=abs(z)
    return z if m<=radius else z*(radius/m)


def apply(view,residual,start,weight):
    n=len(view)
    if (view.shape!=(n,3) or residual.shape!=(n,) or start.shape!=(n,)
            or not 0<=weight<=1 or not np.isfinite(residual).all()):
        raise ValueError('Invalid correction')
    out=view.copy()
    prev=None
    history=[]
    delta=0j
    for i,b in enumerate(point(view)):
        if start[i]==i or not np.isfinite(view[i]).all():
            history.clear()
            delta=0j
        if not np.isfinite(view[i]).all():
            continue
        history.append(bound(residual[i]*weight,6.))
        if len(history)>3:
            history.pop(0)
        desired=sum(history)/len(history)
        delta+=bound(desired-delta,.65)
        aim=b+delta
        if prev is not None:
            aim=last+bound(aim-last,LIMIT*(i-prev))
        out[i,:2]=aim.real,aim.imag
        prev,last=i,aim
    return out
