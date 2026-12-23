"""Causal candidate reliability and a bounded display controller."""
import numpy as np
from route_transfer.online import cap,dot

CUTS=(1.1,.35,.20,.10,.03)


def features(a):
    t=a['t']
    n=len(t)
    b=a['base']
    z=a['z']
    x=a['x']
    v=a['v']
    if (not n or b.shape!=(n,3) or v.shape!=(n,) or z.shape!=(n,) or
            x.shape!=(n,14) or not np.isfinite(t).all() or
            not np.isfinite(z).all() or not np.isfinite(v).all() or
            not np.isfinite(x).all() or np.any(abs(np.diff(t)-.5)>1.e-6)):
        raise ValueError('Bad observations')
    good=np.isfinite(b).all(1)
    base=np.where(good,b[:,0]+1j*b[:,1],0j)
    reset=np.r_[True,(~good[1:])|(~good[:-1])|(b[1:,2]!=b[:-1,2])]
    j=np.arange(n)
    start=np.maximum.accumulate(np.where(reset,j,0))
    level_age=j-start
    u=v.cumsum()
    arc=abs(v).cumsum()
    delta=z-base
    items=[x,level_age.clip(0,60),abs(v),x[:,0]-x[:,2],x[:,7]-x[:,8]]
    quality=np.c_[x[:,0],x[:,1],x[:,4],x[:,7],x[:,8],x[:,6]]
    accum=np.vstack((np.zeros(6),np.cumsum(quality.astype(float),axis=0)))
    for lag in (2,6,12,24,40,60):
        i=np.maximum(j-lag,start)
        step=u-u[i]
        length=arc-arc[i]
        side=delta*(step/np.maximum(1.,abs(step))).conjugate()
        diff0=base-base[i]-step
        diff1=z-z[i]-step
        items.extend((abs(diff0),abs(diff1),abs(delta-delta[i]),abs(delta+diff0),
                      abs(delta-diff1),length,abs(step),side.real,abs(side.imag),
                      abs(diff0)-abs(diff1)))
        items.append((accum[j+1]-accum[i])/(j-i+1)[:,None])
    design=np.column_stack(items)
    # Round off accumulation residuals at coincident points before thresholding.
    return np.round(design,5).astype('f')


def deterministic(x):
    p,other,local,_,level,ratio,_,signal,_,_,_,gap,_,_=x.T
    likely=(p>.33)&(other<.48)&(ratio>.55)&(level>.36)&(signal>.018)
    strength=np.clip(.25+.48*p-.12*other,.25,.73)
    return np.where(likely&(gap<19.),strength,0.)


def request(x,score,cut):
    if score.shape!=(len(x),2) or not np.isfinite(score).all():
        raise ValueError('Invalid predictions')
    advantage=score[:,1]-score[:,0]
    gap=x[:,11]
    active=(advantage>cut)&(score[:,1]>.35)&(gap<30.)&(x[:,0]>.15)&(x[:,5]>.15)
    return np.where(active,np.clip(.38+1.22*advantage,.38,.92),0.)


class Screen:
    def __init__(self):
        self.shown=self.level=None
        self.last=self.offset=0j
        self.gap=0

    def tick(self,b,v,z,fraction):
        if not np.isfinite([v,z,fraction]).all() or not 0.<=fraction<=1.:
            raise ValueError('Invalid correction')
        self.gap+=1
        if not np.isfinite(b).all():
            self.offset=self.last=0j
            self.level=None
            return complex(np.nan,np.nan)
        point=complex(*b[:2])
        if self.shown is None:
            self.shown=point
            self.level=b[2]
            self.gap=0
            return point
        if b[2]!=self.level:
            self.offset=self.last=0j
            self.level=b[2]
        goal=fraction*cap(z-point,20.)
        self.offset+=cap(.38*(goal-self.offset),.96)
        if abs(self.offset)<.01 and not fraction:
            self.offset=0j
        move=point+self.offset-self.shown
        # Only damp unsupported reversals of an active correction, not an unmodified prior.
        if (self.offset and dot(self.last,move)<-.30*abs(self.last)*abs(move) and
              (abs(v)<.12 or dot(move,v)<.45*abs(move)*abs(v))):
            move=.23*move+.28*self.last+.28*v
        if not self.offset and abs(move)<=1.5*self.gap+1.e-9:
            self.last=move
            self.shown=point
        else:
            self.last=cap(move,1.5*self.gap)
            self.shown+=self.last
        self.gap=0
        return self.shown


def screen(a,fraction,key='z'):
    out=np.array(a['base'],dtype=float,copy=True)
    if len(fraction)!=len(out):
        raise ValueError('Bad output length')
    view=Screen()
    for j,(b,v,z,p) in enumerate(zip(a['base'],a['v'],a[key],fraction,strict=True)):
        pos=view.tick(b,v,z,p)
        if np.isfinite(pos):
            out[j,:2]=pos.real,pos.imag
    return out
