"""Compare motion between distinct surveys without a displayed-position prior."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from twin_peak import model as old
from recent_anchor import model as prev, floor
from recovery_map import controller
from altitude_transfer.pressure import require
from route_transfer.online import cap

ARMS=('switched','open','track')
OFFSETS=(*prev.LAGS,20,32)


def temporal(z,valid,base,delta):
    """Compare locations at different epochs against the observed displacement.

    Axes are query, epoch, peak, survey. The two locations for each peer
    survey are alternatives, never two independent votes.
    """
    n,epochs,peaks,surveys=z.shape
    require(epochs==len(OFFSETS) and peaks==2 and surveys>=2,'Invalid retrieval shape')
    require(valid.shape==z.shape==base.shape and delta.shape==(n,epochs),'Axis mismatch')
    out=[]
    for a in range(len(prev.LAGS)):
        parts=[]
        for b in range(epochs):
            if a==b:continue
            # If the anchor at a is older, b is still at or before the query.
            # No pair is allowed to reach across a floor change or a missing tick.
            other=valid[:,b,None,None,:,:]&~np.eye(surveys,dtype=bool)[:,None,:]
            diff=z[:,a,:,:,None,None]-z[:,b,None,None,:,:]
            traveled=delta[:,b]-delta[:,a]
            residual=abs(diff)
            radial=abs(abs(diff+traveled[:,None,None,None,None])-abs(traveled)[:,None,None,None,None])
            def nearest(d):
                return np.min(np.where(other,d,30.),axis=-2).clip(max=30.)
            r=nearest(residual)
            u=nearest(radial)
            # A weaker second peak can support the first but cannot double its weight.
            weight=np.exp(np.minimum(0.,base[:,b,None,None,:,:])*.6)
            joint=(np.exp(-residual**2/18.)*other*weight).max(-2)
            strong=(np.exp(-radial**2/18.)*other*weight).max(-2)
            def repeated(v):
                return np.broadcast_to(v[:,None,None],r.shape[:3])
            parts.extend((r.min(-1),u.min(-1),(r<=4.).sum(-1),(u<=4.).sum(-1),
                          joint.max(-1),joint.sum(-1),strong.sum(-1),
                          repeated(abs(traveled)*valid[:,b].any((1,2))),repeated(np.full(n,(OFFSETS[b]-OFFSETS[a])*.5))))
        out.append(np.stack(parts,-1))
    return np.round(np.stack(out,1),4).astype('f4')


def context(w,f,t,atlas):
    require(set(w)==set(prev.local.FIELDS) and len(w['t'])==len(f),'Unexpected inputs')
    times=t[:,None]-np.array(OFFSETS)
    begin=np.maximum.accumulate(np.where(np.r_[True,f[1:]!=f[:-1]],np.arange(len(f)),0))
    allowed=(times>=begin[t,None])&np.isfinite(f[t,None])
    u,m=np.unique(times.clip(0),return_inverse=True)
    m=m.reshape(times.shape)
    a,ok,x=old.pick(w,f,u,atlas)
    valid=ok[m]&allowed[:,:,None,None]
    trail=np.cumsum(w['v'])
    delta=trail[t,None]-trail[u[m]]
    z=a[m]+delta[:,:,None,None]
    more=temporal(z,valid,x[m,...,1],delta)
    l=len(prev.LAGS)
    z,valid=z[:,:l],valid[:,:l]
    extra=old.support(z,valid)
    for v in (np.broadcast_to(prev.LAGS,(len(t),l))/2.,abs(delta[:,:l])):
        extra.append(np.broadcast_to(v[:,:,None,None],z.shape))
    parts=np.concatenate([x[m[:,:l]],np.stack(extra,-1).astype('f4'),more],-1)
    require(np.isfinite(parts).all() and np.isfinite(z).all(),'Nonfinite observations')
    return z,valid,parts


def train(groups):
    data=[]
    used=seconds=0
    for rows in groups.values():
        for i,w in enumerate(rows):
            other=rows[:i]+rows[i+1:]
            require(len(other)>1 and all(w is not d for d in other),'Overlap')
            t=w['t'].searchsorted(w['mark'][1:,0],side='right')-1
            require((t>=0).all() and np.all(w['mark'][1:,0]-w['t'][t]<=.501),'Timing')
            z,ok,x=context({k:w[k] for k in prev.local.FIELDS},w['f'],t,prev.gallery(other))
            ok&=(w['f'][t]==w['mark'][1:,3])[:,None,None,None]
            e=abs(z-w['z'][1:,None,None,None])
            y=np.select([e<=3.,e<=5.],[1.,.35],default=0.)
            n=ok.sum((1,2,3))
            wt=np.broadcast_to(1./n.clip(1)[:,None,None,None],ok.shape)
            used+=int((n>0).sum())
            seconds+=int(ok[:,:,1].sum())
            data.append((x[ok],y[ok],wt[ok]))
    x,y,wt=(np.concatenate(c) for c in zip(*data))
    require(len(data)==25 and used==1551 and len(y)-seconds==46479 and abs(wt.sum()-used)<1.e-5,'Scope')
    reg=ExtraTreesRegressor(n_estimators=96,max_depth=12,min_samples_leaf=12,max_features=.5,
                            random_state=prev.SEED,n_jobs=1).fit(x,y,sample_weight=wt)
    return reg,dict(records=len(data),queries=used,pairs=len(y),added=seconds,features=x.shape[-1])


def follow(last,fix,velocity):
    """Center, consecutive agreements, quality. No coast across an untrusted epoch."""
    if fix is None or fix[1]<2:
        return None
    z,_,q=fix
    if last is None or abs(z-(last[0]+velocity))>=3.:
        return z,1,q
    return .55*z+.45*(last[0]+velocity),last[1]+1,.5*q+.5*last[2]


def predict(b,w,atlas,reg):
    f=np.where(np.isfinite(b).all(1),b[:,2],np.nan)
    active=floor.permit(b)[:,0]
    proposal={k:b.copy() for k in ARMS}
    last=trail=None
    gated=0
    log=[]
    for lo in range(0,len(f),128):
        t=np.arange(lo,min(lo+128,len(f)))
        z,ok,x=context(w,f,t,atlas)
        p=np.zeros(ok.shape)
        if ok.any():p[ok]=reg.predict(x[ok])
        for j,k in enumerate(t):
            fix=old.vote(z[j],p[j],ok[j],2)
            vel=w['v'][k]
            if k==0 or not np.isfinite(f[k]) or f[k-1]!=f[k]:
                last=trail=None
                gated=0
            else:
                trail=follow(trail,fix,vel)
                here=complex(*b[k,:2])
                if trail and trail[1]>=4:
                    cur,count,q=trail
                    strength=np.clip((q-.12)/.58,0.,1.)*min(1.,(count-3)/4.)
                    target=here+strength*cap(cur-here,22.)
                    proposal['track'][k,:2]=target.real,target.imag
                if fix is None or fix[1]<2:
                    last=None
                    gated=0
                else:
                    cur,_,q=fix
                    count=last[1]+1 if last and abs(cur-last[0]-vel)<2.5 else 1
                    last=(cur,count)
                    gated=(gated+1 if count>1 else 1) if active[k] else 0
                    if count>=3:
                        target=here+.8*q*min(1.,(count-2)/4.)*cap(cur-here,18.)
                        proposal['open'][k,:2]=target.real,target.imag
                        if gated>=3:
                            target=here+.8*q*min(1.,(gated-2)/4.)*cap(cur-here,18.)
                            proposal['switched'][k,:2]=target.real,target.imag
            log.append((np.where(ok[j],z[j],np.nan),np.array([
                np.nan if fix is None else fix[0],
                np.nan if not trail or trail[1]<4 else trail[0]])))
    views={k:controller.show(b,v) for k,v in proposal.items()}
    return views,tuple(np.stack(q) for q in zip(*log))
