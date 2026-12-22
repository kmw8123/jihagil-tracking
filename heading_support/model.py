"""Estimate heading/scale biases only. Never infer an absolute position from pairs."""
import numpy as np

LAGS = (8,16,32,48)
WIDTHS = (6,24)


def limits(level,excluded):
    valid = np.isfinite(level) & ~excluded
    reset = ~valid | np.r_[True,~valid[:-1] | (level[1:]!=level[:-1])]
    return valid,np.maximum.accumulate(np.where(reset,np.arange(len(level)),0))


def evidence(points,p,level,v,excluded):
    n = len(level)
    if (not n or not len(points) or p.shape!=(n,len(points)) or points.shape!=(len(points),3)
            or not np.isfinite(p).all() or np.any(p<0.) or not np.isfinite(v).all()
            or v.shape!=(n,) or excluded.shape!=(n,) or excluded.dtype.kind!='b'):
        raise ValueError('Expected finite half-second grid evidence')
    valid,start = limits(level,excluded)
    q = p*(points[:,2]==level[:,None])*valid[:,None]
    top = np.argsort(-q,axis=1,kind='stable')[:,:6]
    mass = np.take_along_axis(q,top,axis=1)
    xy = (points[:,0]+1j*points[:,1])[top]
    cum = np.cumsum(v)
    i = np.arange(n)
    cols = []
    for lag in LAGS:
        j = (i-lag).clip(0)
        motion = cum-cum[j]
        length = abs(motion)
        ok = (i-lag>=start)&(length>=3.)
        # Products of endpoint weights. Absolute coordinates cancel in every term.
        chord = xy[:,:,None]-xy[j,None,:]
        ratio = chord/np.where(ok,motion,1.+0j)[:,None,None]
        good = (abs(ratio)>.50)&(abs(ratio)<1.60)&(np.abs(np.angle(ratio))<np.pi/3.)
        distance = abs(chord-motion[:,None,None])
        scale = 3.+.18*length
        weight = mass[:,:,None]*mass[j,None,:]*np.exp(-.5*(distance/scale[:,None,None])**2)
        weight *= good & ok[:,None,None]
        total = weight.sum((1,2))
        # Deviations in log scale and signed radians. Shrink weak support to zero.
        yaw = (np.angle(ratio)*weight).sum((1,2))
        stride = (np.log(abs(ratio).clip(.5,1.6))*weight).sum((1,2))
        s = np.cumsum(np.vstack((np.zeros((1,3)),np.c_[total,yaw,stride])),axis=0)
        for width in WIDTHS:
            begin = np.maximum(start,i+1-width)
            amount,a,b = (s[i+1]-s[begin]).T
            denom = .02*width + amount
            cols.append(np.c_[a/denom,b/denom])
    return np.stack(cols,axis=2)


def basis(v,x):
    if x.shape!=(len(v),2,len(LAGS)*len(WIDTHS)):
        raise ValueError('Wrong feature dimensions')
    return np.column_stack((1j*v[:,None]*x[:,0],v[:,None]*x[:,1]))


def adjust(v,x,beta):
    if not np.isfinite(beta).all() or np.shape(beta)!=(2*x.shape[2],):
        raise ValueError('Bad fitted coefficients')
    a,b = np.split(np.asarray(beta),2)
    yaw = (x[:,0]@a).clip(-np.pi/9.,np.pi/9.)
    log_stride = (x[:,1]@b).clip(-np.log(1.2),np.log(1.2))
    rotation = np.exp(1j*yaw)
    factor = np.exp(log_stride)
    return dict(yaw=v*rotation,stride=v*factor,joint=v*rotation*factor)
