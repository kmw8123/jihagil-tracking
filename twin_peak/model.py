"""Pick two distinct reference locations per training walk; support is by walk."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from recent_anchor import model as prev, floor
from signal_sequence import history as h, pair
from recovery_map import controller
from altitude_transfer.pressure import require
from route_transfer.online import cap

ARMS=('first','twin','memory')


def choose(a,record,z):
    starts=np.r_[0,1+np.where(record[1:]!=record[:-1])[0]]
    require(np.array_equal(record[starts],np.arange(len(starts))),'Walk order')
    def best(q):
        scores=np.maximum.reduceat(q,starts,axis=1)
        i=np.minimum.reduceat(np.where(q==scores[:,record],np.arange(len(record)),len(record)),starts,axis=1)
        require(np.all(i<len(record)),'Empty walk')
        return i,scores
    one,top=best(a)
    keep=abs(z[one[:,record]]-z)>=5.
    two,other=best(np.where(keep,a,-np.inf))
    return np.stack((one,two),1),np.stack((top,other),1)


def pick(w,f,t,atlas):
    keys,bank,record=atlas
    x=h.encode(w,w['v'],f,t,keys,'full')
    a=h.rank(x,bank)
    a[x['floor'][:,None]!=bank['floor']]=-np.inf
    i,s=choose(a,record,bank['z'])
    ok=np.isfinite(s)
    s=np.where(ok,s,0.)
    out=[]
    for r in range(2):
        terms=[s[:,r],s[:,r]-s[:,0].max(1,keepdims=True),s[:,r]-s[:,0],np.full_like(s[:,r],r)]
        terms.extend(pair.motion(x,bank,i[:,r]))
        terms.extend(pair.signal(x,bank,i[:,r],'wifi'))
        out.append(np.stack(terms,axis=2).astype('f4'))
    return bank['z'][i],ok,np.round(np.stack(out,1),4)


def support(z,valid):
    # Last two axes are peak and walk. Same-walk alternatives are not peers.
    size=z.shape[-1]
    d=abs(z[...,None,None]-z[:,:,None,None,:,:])
    other=valid[:,:,None,None,:,:]&~np.eye(size,dtype=bool)[:,None,:]
    nearest=np.where(other,d,np.inf).min(axis=-2)
    return [(nearest<=r).sum(-1) for r in (3.,6.)]+[np.minimum(25.,nearest.min(-1))]


def context(w,f,t,atlas):
    require(set(w)==set(prev.local.FIELDS) and len(w['t'])==len(f),'Unexpected inputs')
    times=t[:,None]-np.array(prev.LAGS)
    begin=np.maximum.accumulate(np.where(np.r_[True,f[1:]!=f[:-1]],np.arange(len(f)),0))
    allowed=(times>=begin[t,None])&np.isfinite(f[t,None])
    u,m=np.unique(times.clip(0),return_inverse=True)
    m=m.reshape(times.shape)
    a,ok,x=pick(w,f,u,atlas)
    valid=ok[m]&allowed[:,:,None,None]
    trail=np.cumsum(w['v'])
    delta=trail[t,None]-trail[u[m]]
    z=a[m]+delta[:,:,None,None]
    extra=support(z,valid)
    for v in (np.broadcast_to(prev.LAGS,delta.shape)/2.,abs(delta)):
        extra.append(np.broadcast_to(v[:,:,None,None],z.shape))
    parts=np.concatenate([x[m],np.stack(extra,-1).astype('f4')],-1)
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


def vote(z,p,ok,n):
    def flat(v):
        return v[:,:n].reshape(-1,z.shape[-1])
    return prev.vote(flat(z),flat(p),flat(ok))


def advance(last,fix,velocity):
    if fix is None or fix[1]<2:
        if last is None or last[1]<3 or last[3]>=5:return None
        return last[0]+velocity,last[1],last[2]*.72,last[3]+1
    center,_,quality=fix
    if last is None or abs(center-last[0]-velocity)>=2.5:
        return center,1,quality,0
    return .6*center+.4*(last[0]+velocity),last[1]+1,quality,0


def predict(b,w,atlas,reg):
    f=np.where(np.isfinite(b).all(1),b[:,2],np.nan)
    active=floor.permit(b)[:,0]
    proposal={k:b.copy() for k in ARMS}
    state=dict.fromkeys(ARMS)
    log=[]
    for lo in range(0,len(f),128):
        t=np.arange(lo,min(lo+128,len(f)))
        z,ok,x=context(w,f,t,atlas)
        p=np.zeros(ok.shape)
        if ok.any():p[ok]=reg.predict(x[ok])
        for j,k in enumerate(t):
            fixes=[vote(z[j],p[j],ok[j],n) for n in (1,2)]
            log.append((np.where(ok[j],z[j],np.nan),np.array([np.nan if a is None else a[0] for a in fixes])))
            if not active[k] or k==0 or f[k-1]!=f[k]:
                state=dict.fromkeys(ARMS)
                continue
            here=complex(*b[k,:2])
            for name,fix in zip(ARMS,[*fixes,fixes[1]],strict=True):
                last=state[name]
                vel=w['v'][k]
                if name=='memory':
                    state[name]=advance(last,fix,vel)
                elif fix is None or fix[1]<2:
                    state[name]=None
                else:
                    cur,_,q=fix
                    count=last[1]+1 if last and abs(cur-last[0]-vel)<2.5 else 1
                    state[name]=(cur,count,q,0)
                if state[name] is None:continue
                cur,count,q,_=state[name]
                if count<3:continue
                target=here+.8*q*min(1.,(count-2)/4.)*cap(cur-here,18.)
                proposal[name][k,:2]=target.real,target.imag
    start=np.flatnonzero(active)
    views={}
    for k,v in proposal.items():
        out=controller.show(b,v)
        out[:start[0] if len(start) else len(b)]=b[:start[0] if len(start) else len(b)]
        views[k]=out
    return views,tuple(np.stack(q) for q in zip(*log))
