"""Causal multiscale accelerometer and gyro features. No level, reference or pressure."""
import numpy as np


def sums(x,k):
    c=np.cumsum(x,axis=0)
    out=c.copy()
    out[k:]-=c[:-k]
    return out


def describe(x,yaw,valid):
    if (not len(x) or x.shape!=(len(valid),86) or yaw.shape!=valid.shape or
            not np.isfinite(x).all() or not np.isfinite(yaw).all()):
        raise ValueError('Incorrect inertial channels')
    turn=np.where(valid,yaw,0.)
    # A bounded activity index, not a distance estimate. Angle is relative to start.
    pace=np.clip((x[:,7]-.10)*1.7,0.,1.)*valid
    angle=np.cumsum(turn)
    trace=pace*np.exp(1j*(angle-.5*turn))
    # Signed turn and activity shape, including exits from a bend.
    values=[turn,abs(turn),pace,valid]
    dynamics=x[:,[0,1,2,3,5,7,8,9,10,12,14,16,21,22,26,31,34,37,40]]*valid[:,None]
    for k in (8,16,24,32,40,48,56,64):
        arc=sums(pace,k)
        z=sums(trace,k)
        length=abs(z)
        net=sums(turn,k)
        total=sums(abs(turn),k)
        late=sums(turn,k//2)
        tail=sums(trace,k//2)
        head=z-tail
        dot=tail*head.conj()/np.maximum(.1,abs(tail)*abs(head))
        values.extend([net,total,abs(net),net/total.clip(.1),arc,length,
                       length/arc.clip(1.),late-(net-late),dot.real,dot.imag,
                       abs(tail),abs(head),sums(valid,k)/k])
        if k in (8,24,48):
            avg=sums(dynamics,k)/k
            values.extend([avg,np.sqrt(np.maximum(0.,sums(dynamics**2,k)/k-avg**2))])
    # Preserve the ordering of short left/right arcs across the previous 24 s.
    raw=np.column_stack((turn,abs(turn),pace))
    prev=np.zeros_like(raw)
    for k in range(6,49,6):
        now=sums(raw,k)
        values.append(now-prev)
        prev=now
    result=np.round(np.column_stack(values),5).astype('f4')
    if not np.isfinite(result).all():
        raise ValueError('Missing descriptors')
    return result


def events(prob,threshold):
    """Two consecutive ticks, minimum 12 s apart. A period of quiet rearms a direction."""
    if (not 0.<threshold<1. or prob.ndim!=2 or prob.shape[1]!=3 or
            not np.isfinite(prob).all() or (prob<0).any() or not np.allclose(prob.sum(1),1.)):
        raise ValueError('Invalid event probabilities')
    direction=np.where(prob[:,0]>prob[:,2],-1,1)
    score=np.maximum(prob[:,0],prob[:,2])
    out=np.zeros(len(score),np.int8)
    last=-100
    blocked=0
    quiet=0
    prior=0
    for i,(d,p) in enumerate(zip(direction,score,strict=True)):
        quiet=quiet+1 if blocked and prob[i,1+blocked]<.5*threshold else 0
        if quiet>=8:
            blocked=0
        if d!=blocked and p>=threshold and d==prior and i-last>=24:
            out[i]=d
            blocked=d
            last=i
            quiet=0
        prior=d if p>=threshold else 0
    return out


def pair(pred,end,sign):
    """Diagnostics only. Reserve each observed event for at most one reference."""
    ids=np.flatnonzero(pred)
    free=np.ones(len(ids),bool)
    rows=[]
    for e,d in zip(end,sign,strict=True):
        k=np.flatnonzero(free&(ids>=e-16)&(ids<=e+12)&(pred[ids]==d))
        if len(k):
            j=k[np.argmin(abs(ids[k]-e))]
            free[j]=False
            rows.append((int(e),int(ids[j])))
    return rows


def counts(pred,end,sign):
    pairs=pair(pred,end,sign)
    return dict(references=len(end),fired=int(np.count_nonzero(pred)),matched=len(pairs),
                timely=sum(j<=i for i,j in pairs),extra=int(np.count_nonzero(pred))-len(pairs),
                late=sum(j>i for i,j in pairs),missed=len(end)-len(pairs))
