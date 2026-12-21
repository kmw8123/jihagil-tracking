"""Improved GNSS proposal timing and perturbation checks. Separate from frozen models."""
import numpy as np

def deduplicate(gps,t,start):
    """At each receiver tick keep smallest horizontal radius, newest tie, no future points."""
    tick=np.searchsorted(t,gps[:,0])
    mask=(tick<len(t))&(gps[:,0]>start)&(gps[:,3]>0)&np.isfinite(gps).all(1)
    ids=np.flatnonzero(mask)
    if not len(ids):return gps[:0]
    ix=ids[np.lexsort((-ids,-gps[ids,0],gps[ids,3],tick[ids]))]
    return gps[ix[np.r_[True,np.diff(tick[ix])!=0]]]

def spaced(t,indices,seconds=2.5):
    selected=[]
    last=np.inf
    for i in indices[::-1]:
        if last-t[i]>=seconds:
            selected.append(i)
            last=t[i]
    return np.array(selected,int)

def advance(fix,rotation,path,i,j):
    return fix+rotation*(path[i]-path[j])

def register(s,geo,t,seed=434,keep=120):
    from .beam import raster
    grid,origin=raster(geo)
    rng=np.random.default_rng(seed)
    gps=s['gps']
    acc=gps[:,2];pos=gps[:,0]+1j*gps[:,1]
    delta=s['delta']
    path=np.cumsum(delta)
    fl=s['level']
    ix=np.searchsorted(geo['levels'],fl)
    q=np.full(keep,s['origin'],complex)
    angle=np.arange(keep)*2*np.pi/keep
    scale=np.ones(keep)
    prior=np.zeros(keep)
    out=np.zeros(len(t),complex)
    for i in range(len(t)):
        q=q+delta[i]*scale*np.exp(1j*angle)
        if i%4:
            out[i]=out[i-1]+delta[i]*np.exp(1j*angle[0])*scale[0]
            continue
        jitter=rng.normal(0,.92,(2,keep))
        cand=np.r_[q,q+jitter[0]+1j*jitter[1]]
        ang=np.r_[angle,angle+rng.normal(0,.13,keep)]
        stride=np.r_[scale,scale+rng.normal(0,.035,keep)].clip(.75,1.4)
        cost=np.r_[prior,prior+.11]
        j=np.arange(max(i-71,0),i+1)
        fixes=spaced(t,j[acc[j]<=45])
        if len(fixes) and t[i]-t[fixes[0]]<=4 and i>=12:
            k=fixes[0]
            radius=max(6,min(16,acc[k]))
            proposal=pos[k]+radius*(rng.normal(size=keep)+1j*rng.normal(size=keep))
            bearing=rng.uniform(-np.pi,np.pi,keep)
            ratios=rng.uniform(.9,1.2,keep)
            cand=np.r_[cand,advance(proposal,ratios*np.exp(1j*bearing),path,i,k)]
            ang=np.r_[ang,bearing]
            stride=np.r_[stride,ratios]
            cost=np.r_[cost,np.full(keep,2.5)]
        recent=np.arange(i,max(i-72,-1),-4)
        rot=stride*np.exp(1j*ang)
        loc=cand[:,None]+rot[:,None]*(path[recent]-path[i])-origin
        a=np.rint(loc.real).astype(int);b=np.rint(loc.imag).astype(int)
        gap=grid[ix[recent],a.clip(0,grid.shape[1]-1),b.clip(0,grid.shape[2]-1)]
        cost+=.30*np.log1p((gap/3.3)**2).sum(1)+.5*((stride-1)/.15)**2
        if i<72:cost+=3*np.log1p((abs(cand-rot*path[i]-s['origin'])/3.5)**2)
        if len(fixes):
            err=abs(cand[:,None]+rot[:,None]*(path[fixes]-path[i])-pos[fixes])
            cost+=1.25*np.log1p((err/np.maximum(7,acc[fixes]))**2).sum(1)
        cost-=cost.min()
        best=cost.argmin()
        w=np.exp(-.87*cost)*(abs(cand-cand[best])<6)
        out[i]=w@cand/w.sum()
        probability=np.exp(-.54*cost)
        take=np.r_[best,np.searchsorted(np.cumsum(probability),rng.random(keep-1)*probability.sum())]
        q=cand[take];angle=ang[take];scale=stride[take]
        prior=.25*cost[take]
    return np.c_[out.real,out.imag,fl]

def refreshed(raw,o,start,geo,model):
    import json
    from .beam import state
    from .selector import penalties
    from .service import infer
    from tracking.source import ROOT
    raw={**raw,"GNSS":deduplicate(raw["GNSS"],o["t"],start[0])}
    w=json.loads((ROOT/'floors/linear_2022.json').read_text())
    a=infer(raw,o,start,geo,model)
    s=state(raw,start,o,geo,model,w)
    s['level']=a[:,2].copy()
    b=register(s,geo,o['t'])
    ca=penalties(a,geo,s)
    cb=penalties(b,geo,s)
    output=a.copy()
    alternative=False;switches=0
    for i,(left,right) in enumerate(zip(ca,cb)):
        if i>12 and (left-right)*(-1 if alternative else 1)>.32:
            alternative=not alternative
            switches+=1
        if alternative:output[i]=b[i]
    return dict(pf=a,registration=b,hybrid=output),switches
