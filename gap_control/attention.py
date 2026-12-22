"""Select past fixes by agreement after motion compensation. No absolute coordinates as features."""
import numpy as np
from corridor_bank.network import infer

LAGS=np.array([0,1,2,3,4,6,8,10,12,16,20,24])
HISTORY=int(max(LAGS))+1


def evidence(points,p,level):
    q=np.where(np.asarray(level)[:,None]==points[:,2],p,0.)
    return np.column_stack([q.sum(1),q.max(1),np.sum(q*q,axis=1)])


def batch(z,v,level,signal,index=None):
    """Candidate j transported to t with displacements j+1..t. Reset at every level boundary."""
    n=len(z)
    if len(v)!=n or len(level)!=n or signal.shape!=(n,3) or not np.isfinite(v).all():
        raise ValueError('Unexpected motion inputs')
    valid=np.isfinite(level)&np.isfinite(z)
    if index is None:index=np.flatnonzero(valid)
    if not valid[index].all():raise ValueError('Invalid current level')
    cut=~valid|np.r_[True,(level[1:]!=level[:-1])|~valid[:-1]]
    first=np.maximum.accumulate(np.where(cut,np.arange(n),0))
    j=index[:,None]-LAGS
    good=j>=first[index,None]
    j=np.maximum(j,first[index,None])
    u=np.cumsum(v)
    distance=np.cumsum(abs(v))
    back=u[index,None]-u[j]
    travel=distance[index,None]-distance[j]
    y=z[j]+back
    step=y-y[:,:1]
    norm=abs(step)
    pairs=abs(y[:,:,None]-y[:,None,:])
    vote=np.exp(-.5*(pairs/3.)**2)*good[:,None,:]
    support=vote.sum(2)/good.sum(1,keepdims=True)
    consensus=(y*good).sum(1,keepdims=True)/good.sum(1,keepdims=True)
    speed=abs(v[j])
    dot=(step*back.conj()).real/(abs(back)+.1)
    ortho=abs((step*back.conj()).imag)/(abs(back)+.1)
    # Signal at capture, difference from now, and normalized temporal geometry.
    mass=signal[j]
    shape=np.stack([np.broadcast_to(LAGS,y.shape)/24.,travel,travel-abs(back),
        speed,np.log1p(norm),np.log1p(abs(y-consensus)),support,
        np.arcsinh(dot),np.log1p(ortho),support-support[:,:1]],axis=-1)
    x=np.concatenate([shape,mass,mass-mass[:,:1]],axis=-1)
    return y,good,x.astype('f4')


def combine(y,mask,x,net):
    w=infer(x,mask,net)
    # Winsorize far corrections so an old wrong corridor cannot pull across a building.
    delta=y-y[:,:1]
    delta*=np.minimum(1.,6./np.maximum(abs(delta),1.e-7))
    return y[:,0]+(delta*w).sum(1)


def predict(z,v,level,signal,net):
    i=np.flatnonzero(np.isfinite(level)&np.isfinite(z))
    out=np.full(len(z),complex(np.nan))
    for a in range(0,len(i),256):
        idx=i[a:a+256]
        out[idx]=combine(*batch(z,v,level,signal,idx),net)
    return out
