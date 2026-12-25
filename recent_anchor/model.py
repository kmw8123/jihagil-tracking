"""History retrieval from other measured walk landmarks, using causal sensor inputs."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor

from altitude_transfer.pressure import require
from local_radio17 import model as local
from recovery_map import controller
from route_transfer.online import cap
from signal_sequence import history as h, pair

LAGS=(0,4,8,12)
ARMS=('weak_hybrid','now','recent','confirmed')
SEED=2512


def gallery(rows):
    keys=h.channels(rows)
    parts=[h.marker(row,keys) for row in rows]
    return keys,h.join(parts),np.repeat(np.arange(len(rows)),[len(r['z']) for r in parts])


def candidates(w,f,ticks,atlas):
    """One vote per reference walk per tick. Search without horizontal position priors."""
    require(set(w)==set(local.FIELDS) and len(w['t'])==len(f),'Unexpected query input')
    keys,bank,record=atlas
    x=h.encode(w,w['v'],f,ticks,keys,'full')
    a=h.rank(x,bank)
    match=x['floor'][:,None]==bank['floor']
    a[~match]=-np.inf
    starts=np.r_[0,1+np.where(record[1:]!=record[:-1])[0]]
    scores=np.maximum.reduceat(a,starts,axis=1)
    best=np.minimum.reduceat(np.where(a==scores[:,record],np.arange(len(record)),len(record)),starts,axis=1)
    assert np.all(best<len(record))
    score=np.take_along_axis(a,best,axis=1)
    allowed=np.isfinite(score)
    score=np.where(allowed,score,0)
    parts=[score,score-score.max(1,keepdims=True)]
    parts.extend(pair.motion(x,bank,best))
    parts.extend(pair.signal(x,bank,best,'wifi'))
    features=np.stack(parts,axis=2).astype('f4')
    return bank['z'][best],allowed,np.round(features,4)


def context(w,f,ticks,atlas):
    """Project each recent landmark forward. Discard history across gaps or level changes."""
    timeline=ticks[:,None]-np.array(LAGS)
    begin=np.maximum.accumulate(np.where(np.r_[True,f[1:]!=f[:-1]],np.arange(len(f)),0))
    lag_valid=(timeline>=begin[ticks,None])&np.isfinite(f[ticks,None])
    unique,mapping=np.unique(timeline.clip(0),return_inverse=True)
    mapping=mapping.reshape(timeline.shape)
    a,b,c=candidates(w,f,unique,atlas)
    valid=b[mapping]&lag_valid[:,:,None]
    xy=np.cumsum(w['v'])
    delta=xy[ticks,None]-xy[unique[mapping]]
    z=a[mapping]+delta[:,:,None]
    width=valid.shape[2]
    extra=[]
    dist=abs(z[:,:,:,None]-z[:,:,None,:])
    other=valid[:,:,None,:]&~np.eye(width,dtype=bool)
    for radius in (3.,6.):
        extra.append(((dist<=radius)&other).sum(-1))
    extra.append(np.minimum(25.,np.where(other,dist,np.inf).min(-1)))
    for row in (np.broadcast_to(LAGS,delta.shape)/2.,abs(delta)):
        extra.append(np.broadcast_to(row[:,:,None],z.shape))
    x=np.concatenate((c[mapping],np.stack(extra,axis=-1).astype('f4')),axis=-1)
    require(np.isfinite(x).all() and np.isfinite(z).all(),'Corrupt observations')
    return z,valid,x


def train(groups):
    data=[]
    used=0
    for rows in groups.values():
        for i,w in enumerate(rows):
            held=rows[:i]+rows[i+1:]
            require(len(held)>1 and all(r is not w for r in held),'Reference overlap')
            t=w['t'].searchsorted(w['mark'][1:,0],side='right')-1
            require(np.all(t>=0) and np.all(w['mark'][1:,0]-w['t'][t]<=.501),'Timing')
            z,valid,x=context({k:w[k] for k in local.FIELDS},w['f'],t,gallery(held))
            valid &= (w['f'][t]==w['mark'][1:,3])[:,None,None]
            error=abs(w['z'][1:,None,None]-z)
            target=np.select([error<=3.,error<=5.],[1.,.35],default=0.)
            n=valid.sum((1,2))
            weight=np.broadcast_to(1/np.maximum(1,n)[:,None,None],valid.shape)
            data.append((x[valid],target[valid],weight[valid]))
            used+=int((n>0).sum())
    x,y,weight=(np.concatenate(col) for col in zip(*data))
    require(abs(weight.sum()-used)<1e-6 and (y==1).any() and (y==0).any(),'Training targets')
    reg=ExtraTreesRegressor(n_estimators=96,max_depth=12,min_samples_leaf=12,
            max_features=.5,random_state=SEED,n_jobs=1).fit(x,y,sample_weight=weight)
    return reg,dict(records=len(data),queries=used,pairs=len(y),features=x.shape[1],
                    within3=int((y==1).sum()),between3and5=int((y==.35).sum()))


def vote(z,prob,valid):
    # Each contributing walk gets at most its strongest support per cluster.
    rows,cols=np.nonzero(valid)
    if not len(rows):return None
    points=z[rows,cols]
    p=prob[rows,cols]
    close=abs(points[:,None]-points[None,:])<=4.
    mass=np.zeros((len(p),z.shape[1]))
    for j in range(z.shape[1]):
        ix=cols==j
        if ix.any():
            mass[:,j]=(close[:,ix]*p[ix]).max(axis=1)
    best=mass.sum(1).argmax()
    own=close[best]
    weights=(own*p**2)/np.maximum(1,np.bincount(cols[own],minlength=z.shape[1])[cols])
    if weights.sum()<1e-8:return None
    center=weights@points/weights.sum()
    peers=int((mass[best]>=.35).sum())
    consensus=mass[best].sum()/np.maximum(mass.max(0).sum(),1e-8)
    quality=np.clip((mass[best].max()-.20)/.6,0.,1.)*min(1.,consensus/.6)
    return center,peers,quality


def predict(display,w,atlas,reg):
    f=np.where(np.isfinite(display).all(1),display[:,2],np.nan)
    views={k:display.copy() for k in ARMS[1:]}
    last=None
    for lo in range(0,len(f),192):
        t=np.arange(lo,min(lo+192,len(f)))
        z,valid,x=context(w,f,t,atlas)
        p=np.zeros(valid.shape)
        if valid.any():p[valid]=reg.predict(x[valid])
        for j,idx in enumerate(t):
            if not np.isfinite(f[idx]):
                last=None
                continue
            here=complex(*display[idx,:2])
            if idx==0 or f[idx-1]!=f[idx]:last=None
            for name,end in [('now',1),('recent',len(LAGS))]:
                result=vote(z[j,:end],p[j,:end],valid[j,:end])
                if result is None:
                    if name=='recent':last=None
                    continue
                center,peers,quality=result
                diff=.8*quality*cap(center-here,18.)
                prop=here+diff
                views[name][idx,:2]=(prop.real,prop.imag)
                if name=='recent':
                    run=last[1]+1 if last and abs(center-last[0]-w['v'][idx])<2.5 else 1
                    last=(center,run) if peers>=2 else None
                    if last and run>=3:
                        val=here+diff*min(1.,(run-2)/4.)
                        views['confirmed'][idx,:2]=(val.real,val.imag)
    return {k:controller.show(display,v) for k,v in views.items()}
