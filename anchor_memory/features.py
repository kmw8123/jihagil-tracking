"""A bank of past screen offsets advanced to the present by observed motion only."""
import numpy as np
from .base import before,xy

LAGS=np.array([2,4,6,10,15,20,30,40,60])


def surrogate(s,v,r):
    """A training-only display with a second estimate from held-session radio matching."""
    mark=np.arange(len(s))
    j=mark//2
    f=s[:,2]
    z=xy(s)
    start=before(f)
    u=v.cumsum()
    a=r['z'][j]+(u-u[j*2])[:,None]
    score=r['score'][j]
    delta=abs(a-a[:,:1])
    w=np.exp((score-score[:,:1])/4.)*(delta<=4.)*(score>0)
    goal=(w*a).sum(1)/w.sum(1).clip(1.)
    usable=(score[:,0]>=5.)&(j*2>=start)
    out=s.copy()
    pos=None
    for i in mark:
        if not np.isfinite(s[i]).all():
            pos=None
            continue
        if i==start[i] or pos is None:
            pos=z[i]
        else:
            dest=goal[i] if usable[i] else z[i]
            pos+=(dest-pos)*min(1.,1.5/max(1.e-7,abs(dest-pos)))
        out[i,:2]=pos.real,pos.imag
    return out


def weights(r,z):
    score=r['score']
    dist=abs(r['z']-z[:,None])
    w=np.exp((score-score[:,:1])/4.)*(score>0)
    support=np.exp(-.5*(dist/4.)**2)
    return np.column_stack([score[:,0],score[:,0]-score[:,1],(w*support).sum(1),
               np.max(score*support,1),dist[:,0].clip(max=80),r['direction'][:,0],
               r['mag'][:,0],r['wifi'][:,0],r['ble'][:,0],r['instant'][:,0]])


def prepare(s,v,r):
    i=r['ticks']
    if not np.array_equal(i,np.arange(0,len(v),2)) or s.shape!=(len(v),3) or not np.isfinite(v).all():
        raise ValueError('Motion clock')
    valid=np.isfinite(s).all(1)
    start=before(np.where(valid,s[:,2],np.nan))[i]
    z=np.where(valid[i],xy(s)[i],0j)
    u=v.cumsum()[i]
    length=abs(v).cumsum()[i]
    delta=z-u
    n=np.arange(len(i))
    # Half-second offsets are rounded up to the first complete observation on this level.
    begin=(start+1)//2
    last=np.maximum.accumulate(np.where(r['fresh'],n,-1000))
    recent=np.where(last>=begin,n-last,1000)
    anchor=[weights(r,z),np.minimum(n-begin,60)[:,None],np.minimum(recent,30)[:,None]]
    for lag in (2,5,10,20):
        k=np.maximum(begin,n-lag)
        m=u-u[k]
        x=z-z[k]
        anchor.append(np.column_stack([abs(delta-delta[k]),abs(m),abs(x),length-length[k],
            (x*m.conj()).real/np.maximum(.2,abs(x)*abs(m))]))
    return dict(z=z,u=u,delta=delta,begin=begin,support=np.column_stack(anchor),
                length=length,valid=valid[i],packets=np.r_[0,r['fresh'].cumsum()])


def candidates(state,r,t):
    u=state['u']
    z=state['z']
    d=state['delta']
    j=t[:,None]
    a=j-LAGS
    valid=(a>=state['begin'][j])&state['valid'][j]
    k=a.clip(0)
    valid&=state['valid'][k]
    valid=np.c_[valid,valid&(r['score'][k,0]>0)]
    alt=np.concatenate((np.zeros_like(k),np.ones_like(k)),1).astype(bool)
    k=np.tile(k,(1,2))
    origin=np.where(alt,r['z'][k,0],z[k])
    choice=origin+u[j]-u[k]
    offset=choice-z[j]
    move=u[j]-u[k]
    shown=z[j]-z[k]
    walked=state['length'][j]-state['length'][k]
    def along(x,y):
        return (x*y.conj()).real/np.maximum(.1,abs(x)*abs(y))
    inputs=[alt,abs(origin-z[k]),j-k,abs(offset),abs(move),abs(shown),walked,along(move,shown),along(offset,move),
            along(offset,shown),abs(move)/walked.clip(.1),abs(shown)/walked.clip(.1),
            state['packets'][j+1]-state['packets'][k+1]]
    error=abs(choice[:,:,None]-r['z'][t,None,:])
    scores=r['score'][t,None,:]
    agreement=np.exp(-.5*(error/4.)**2)
    inputs.extend([np.max(agreement*scores,2),np.max(agreement*(scores>0),2),
                   (agreement*np.exp((scores-scores[:,:,:1])/4.)*(scores>0)).sum(2)])
    # Accumulation over the intervening trajectory, without future observations.
    for den in (1,2,3):
        middle=k+((j-k)*den)//4
        inputs.extend([abs(d[middle]-(origin-u[k])),abs(d[middle]-d[j]),abs(z[middle]-z[k]),
                       abs(u[middle]-u[k]),along(u[middle]-u[k],z[middle]-z[k])])
    pair=abs(choice[:,:,None]-choice[:,None])
    for radius in (2.,5.):
        inputs.extend([((pair<radius)&valid[:,None]).sum(2),
                       ((abs(offset)<radius)&valid).sum(1)[:,None]])
    inputs.extend(coverage(state,r,t,choice))
    local=state['support']
    a=np.concatenate([np.stack(np.broadcast_arrays(*inputs),axis=2),local[k],
                      np.broadcast_to(local[j],(*k.shape,local.shape[-1]))],axis=2)
    if not np.isfinite(a).all():
        raise ValueError('Invalid memory features')
    return choice,valid,np.round(a,4).astype('f4')


def coverage(state,r,t,choice):
    # Keep one vote per measurement interval. Distinct survey repeats are not new receptions.
    a=t[:,None]-np.arange(60)[None,:]
    fresh=a>=state['begin'][t,None]
    a=a.clip(0)
    z=r['z'][a]+(state['u'][t,None]-state['u'][a])[:,:,None]
    points=np.c_[choice,state['z'][t]].astype('complex64')
    score=r['score'][a]
    ok=(score>0)&fresh[:,:,None]
    strength=(np.minimum(1.,score/20.)*np.exp((score-score[:,:,:1])/5.)*ok).astype('f4')
    near=abs(points[:,:,None,None]-z.astype('complex64')[:,None])
    # Smooth radial support and a separate count of bins within the 5 m objective.
    smooth=(strength[:,None]/(1.+near**2/9.)).max(3)
    hit=((near<=5.)&ok[:,None]).any(3)
    event=r['fresh'][a][:,None,:]
    for weight in (smooth,hit,hit&event):
        groups=weight.reshape(len(t),len(points[0]),6,10)
        for value in (groups.sum((2,3)),groups.max(3).sum(2),groups[:,:,:2].sum((2,3))):
            yield value[:,:-1]
            yield value[:,-1:]
    for j in range(6):
        peak=smooth[:,:,j*10:j*10+10].max(2)
        yield peak[:,:-1]-peak[:,-1:]
