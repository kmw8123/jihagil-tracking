"""Rotation- and translation-invariant horizontal alternatives from two causal replays."""
import numpy as np
from signal_sequence.early import before

LAGS=(2,4,8,12,16,24,36)
NAMES=tuple('imu'+str(k) for k in LAGS)+('coast','masked','forward','ahead','back','behind')
CORE=('motion','survey','shadow','marker')
COLUMNS={'motion':('motion',),'tracks':('motion','survey','shadow'),'points':CORE}


def xy(s):
    return s[:,0]+1j*s[:,1]


def dot(x,y):
    return (x*y.conj()).real/np.maximum(.05,abs(x)*abs(y))


def block(*items):
    return np.stack(np.broadcast_arrays(*items),axis=-1)


def candidates(s,aux,v,t,atlas):
    """Build at requested ticks. No target or reference clock is provided here."""
    n=len(s)
    if (not n or s.shape!=(n,3) or aux.shape!=s.shape or v.shape!=(n,) or
            not np.isfinite(v).all() or t.ndim!=1 or t.dtype.kind not in 'iu'
            or (t<0).any() or (t>=n).any()):
        raise ValueError('Invalid stream')
    full=np.isfinite(s).all(1)
    other=np.isfinite(aux).all(1)&full&(aux[:,2]==s[:,2])
    x=np.where(full,xy(s),0j)
    y=np.where(other,xy(aux),x)
    f=np.where(full,s[:,2],np.nan)
    start=before(f)
    u=v.cumsum()
    dist=abs(v).cumsum()
    i=np.arange(n)
    alt_start=np.maximum(start,np.maximum.accumulate(np.where(other,0,i+1)))
    close=other&(abs(x-y)<=2.)
    latest=np.maximum.accumulate(np.where(close,i,-10000))
    t=t.astype(np.int64)
    j=t[:,None]
    a=j-2*np.array(LAGS)
    same=a>=start[j]
    k=np.maximum(a,start[j])
    shift=x[k]+u[j]-u[k]-x[j]
    last=latest[t]
    valid=(last>=alt_start[t])&(t-last<=40)
    last=np.where(valid,last,t)
    coast=x[last]+u[t]-u[last]-x[t]
    heading=u[t]-u[np.maximum(t-5,start[t])]
    step=heading/np.maximum(2.5,abs(heading))
    extrap=step[:,None]*np.array([1.5,3.,-1.5,-3.])
    delta=np.column_stack([shift,coast,y[t]-x[t],extrap])
    ok=np.column_stack([same,valid,other[t],np.tile((t>=start[t]+5)[:,None],(1,4))])
    ok&=full[j]&(abs(delta)>=.6)&(abs(delta)<=22.)
    if delta.shape[1]!=len(NAMES):
        raise ValueError('Candidates')
    choices=x[j]+delta
    # No motion-only feature depends on the other tracker, even when a radio-free
    # candidate is present. Exclude those two candidate columns in that arm.
    heading=heading[:,None]
    from_aux=np.array([k in ('coast','masked') for k in NAMES])
    move=u[j]-u[k]
    shown=x[j]-x[k]
    length=dist[j]-dist[k]
    side=delta*heading.conj()/abs(heading).clip(.1)
    motion=[abs(delta),dot(delta,heading),side.real,abs(side.imag),abs(heading),
            np.minimum(60,t-start[t])[:,None]]
    shadow=[other[j],abs(y[j]-x[j]),dot(y[j]-x[j],delta),abs(choices-y[j]),
            valid[:,None],abs(coast)[:,None],abs(delta-coast[:,None]),
            (t-last)[:,None],from_aux]
    for h in (0,1,2,4,5):
        def col(z):
            return z[:,h:h+1]
        lag=col(k)
        q=col(shift)
        m=col(move)
        r=col(shown)
        recent=lag>=alt_start[j]
        motion.extend([col(same),abs(m),abs(r),abs(q),col(length),dot(r,m),
                       dot(delta,q),abs(delta-q),dot(delta,m),abs(m)/col(length).clip(.1)])
        aux_shift=y[lag]+m-y[j]
        shadow.extend([recent,abs(aux_shift)*recent,dot(aux_shift,q)*recent,
                       abs(y[lag]-x[lag])*recent,abs(choices-y[lag]-m)*recent])
    levels=np.where(full[t],s[t,2],0.)
    p=np.column_stack([x[t],choices])
    descriptors=atlas.describe(p.ravel(),np.repeat(levels,p.shape[1]),
                               np.repeat(heading.ravel(),p.shape[1]))
    geom=descriptors.reshape(len(t),p.shape[1],6)
    local=geom[:,1:]
    base=geom[:,:1]
    indices=[0,2,3,4,5]
    edges=[]
    for group in (indices,[1]):
        edges.append(np.concatenate([local[:,:,group],np.broadcast_to(base[:,:,group],
                      local[:,:,group].shape),local[:,:,group]-base[:,:,group]],axis=2))
    blocks=dict(motion=block(*motion),shadow=block(*shadow),survey=edges[0],marker=edges[1])
    if not all(np.isfinite(x).all() for x in blocks.values()):
        raise ValueError('Nonfinite features')
    data={k:np.round(val,4).astype('f4') for k,val in blocks.items()}
    return dict(delta=delta,ok=ok,data=data)


def mask(state,arm):
    if arm not in COLUMNS:
        raise ValueError('Unknown arm')
    valid=state['ok'].copy()
    if arm=='motion':
        valid[:,[NAMES.index('masked'),NAMES.index('coast')]]=False
    return valid


def flatten(data,arm):
    return np.concatenate([data[k] for k in COLUMNS[arm]],axis=-1)
