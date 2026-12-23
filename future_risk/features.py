"""Features for one current tick at a time, and training-only targets."""
import numpy as np
from history_rank import estimator as est
from . import check

SECONDS=(4,8)


def align(t,marks,sec):
    k=t.searchsorted(marks,side='right')-1
    check(sec in SECONDS and (k>=0).all() and np.allclose(np.diff(t),.5,atol=1.e-6,rtol=0.)
          and (marks-t[k] <= .501).all(),'Unexpected clock')
    return k,k-sec*2


def evidence(a,view,radio,ticks):
    s,v=a['s'],a['v']
    options,x,valid=est.evidence(s,view,v,a['z'],a['score'],radio,ticks)
    good,begin=est.segments(s,view,v)
    # The current location plus *future measured steps as they arrive*
    # differs from the baseline, which will keep assimilating new fixes.
    valid[:,0]=good[ticks] & (ticks>begin[ticks])
    available=valid[:,0].copy()
    track=np.nan_to_num(est.coord(view))
    raw=np.nan_to_num(est.coord(s))
    vel=np.where(np.isfinite(v),v,0j)
    u=np.cumsum(vel,dtype=complex)
    length=np.cumsum(abs(vel),dtype=float)
    step=np.diff(track,prepend=track[0])
    err=np.cumsum(abs(step-vel),dtype=float)
    dist=np.cumsum(abs(step),dtype=float)
    features=[x[:,0,:],np.stack((valid.sum(1),ticks-begin[ticks],
                 np.max(abs(options-options[:,0:1])*valid,axis=1)),axis=1)]
    for back in (4,8,16,24,40):
        j=np.maximum(begin[ticks],ticks-back)
        change=track[ticks]-track[j]
        prior=raw[ticks]-raw[j]
        move=u[ticks]-u[j]
        disagreement=abs(change-move)
        scale=np.maximum(.01,length[ticks]-length[j])
        features.append(np.stack((abs(change),abs(prior),abs(move),disagreement,
            abs(prior-move),abs(prior-change),disagreement/scale,err[ticks]-err[j],
            dist[ticks]-dist[j],scale,abs(move)/scale,(change*move.conj()).real/scale),axis=1))
    feat=np.column_stack(features).astype(np.float32)
    check(np.isfinite(feat).all(),'Invalid past input')
    return feat,options,x,valid,available


def candidate_features(feat,x,row,col):
    return np.column_stack((x[row,col],feat[row],col.astype(np.float32)))


def utility(distance):
    return .65*(distance<=5.)+.15*(distance<=3.)+.20*np.exp(-.5*(distance/4.)**2)


def examples(a,view,marks,truth,radio,sec):
    k,j=align(a['t'],marks[:,0],sec)
    good,begin=est.segments(a['s'],view,a['v'])
    eligible=(j>=0)&good[k]&(view[k,2]==marks[:,3])
    idx=np.flatnonzero(eligible)
    feat,opt,x,valid,available=evidence(a,view,radio,j[idx])
    idx=idx[available]
    feat=feat[available]
    opt,x,valid=opt[available],x[available],valid[available]
    row,col=np.nonzero(valid)
    endpoint=k[idx]
    now=j[idx]
    # Future inputs are used only on this side of the training boundary.
    u=np.cumsum(np.where(np.isfinite(a['v']),a['v'],0j),dtype=complex)
    base=abs(est.coord(view)[endpoint]-truth[idx])
    back=truth[idx]-(u[endpoint]-u[now])
    gain=utility(abs(opt[row,col]-back[row]))-utility(base[row])
    reset=now<begin[endpoint]
    gain[reset[row]]=0.
    weight=1./valid.sum(1)[row]
    target=(base>5.).astype(int)
    return (feat,target,candidate_features(feat,x,row,col),gain,weight),dict(
        marks=len(k),before=int((j<0).sum()),rows=len(target),miss=int(target.sum()),
        reset=int(reset.sum()),pairs=len(row))
