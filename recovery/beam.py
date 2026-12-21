"""Rolling map registration. Experimental successor to the frozen tracking/ benchmark."""
import numpy as np
from scipy.ndimage import distance_transform_edt
from tracking.motion import predict,DT
from tracking.attitude import propagate
from tracking.filter import floor_track,fixes,xy
from floors.model import infer

def raster(geo):
    xyz=geo['xyz']
    lo=np.floor(xyz[:,:2].min(0)).astype(int)-15
    dims=(xyz[:,:2].max(0)-lo+15).astype(int)
    if dims.prod()>2_500_000:raise ValueError('Only local metric maps supported')
    levels=geo['levels']
    heights=geo.get('heights',levels*geo['height'])
    grids=[]
    for h in heights:
        a=np.ones(dims,bool)
        uv=np.rint(xyz[abs(xyz[:,2]-h)<=1.8,:2]-lo).astype(int)
        if len(uv):a[uv[:,0],uv[:,1]]=False
        grids.append(distance_transform_edt(a).clip(0,25))
    return np.stack(grids),complex(*lo)

def state(raw,start,obs,geo,weights,clf):
    p0=complex(*xy(start[None],geo['origin'])[0])
    v=predict(obs,weights)
    rot=propagate(raw,start[0],obs['t'])
    heading=np.cumsum(rot)
    delta=(v*DT)*np.exp(1j*(heading-.5*rot))
    gps=fixes(raw,obs['t'],start[0],geo['origin'])
    pressure=np.isfinite(obs['p'][0])
    if pressure:
        level=floor_track(obs,geo,start[3])[:,1]
    else:level=infer(obs,start[3],geo['levels'],clf)
    return dict(delta=delta,gps=gps,level=level,pressure=pressure,origin=p0)

def wireless_series(est):
    z=est[:,0]+1j*est[:,1]
    out=np.zeros_like(z);conf=np.zeros(len(z))
    for i in range(len(z)):
        ind=slice(max(0,i-9),i+1)
        cl=z[ind]
        w=np.maximum(0,est[ind,3]-.035)
        if w.sum()<.06:continue
        near=(abs(cl[:,None]-cl[None,:])<=7)
        w=w*near[(near@w).argmax()]
        out[i]=cl@w/w.sum()
        conf[i]=min(1,w.sum()/1.6)
    return out,conf

def locate(state,geo,radio=None,seed=434,spread=1.0,keep=120):
    """Past 36s of IMU motion fitted to map and recent fixes. Parallel candidates can recover."""
    grid,origin=raster(geo)
    rng=np.random.default_rng(seed)
    rnd=rng.normal
    delta=state['delta']
    gps=state['gps']; acc=gps[:,2]
    pos=gps[:,0]+1j*gps[:,1]
    path=np.cumsum(delta)
    rf=radio is not None
    if rf:
        rp,conf=wireless_series(radio)
    # A floor label is independent of horizontal estimates, avoiding self-confirming map locks.
    fl=state['level'].copy()
    if rf and not state['pressure']:
        for i in range(len(fl)):
            s=slice(max(0,i-20),i+1)
            ids=np.searchsorted(geo['levels'],radio[s,2]).clip(0,len(geo['levels'])-1)
            vote=np.bincount(ids,weights=radio[s,3])
            if vote.max()>1.2 and vote.max()>=.63*vote.sum():fl[i]=geo['levels'][np.argmax(vote)]
    ix=np.searchsorted(geo['levels'],fl)
    n=len(fl)
    out=np.zeros(n,complex)
    q=np.full(keep,state['origin'],complex)
    angle=np.arange(keep)*2*np.pi/keep
    scale=np.ones(keep)
    prior=np.zeros(keep)
    for i in range(n):
        q=q+delta[i]*scale*np.exp(1j*angle)
        if i%4:
            out[i]=out[i-1]+delta[i]*np.exp(1j*angle[0])*scale[0]
            continue
        size=len(q)
        # Preserve survivors, propose around each and recover from strong independent observations.
        jitter=rnd(0,.92*spread,(2,size))
        cand=np.r_[q,q+jitter[0]+1j*jitter[1]]
        ang=np.r_[angle,angle+rnd(0,.13*spread,size)]
        stride=np.r_[scale,scale+rnd(0,.035,size)].clip(.75,1.4)
        cost=np.r_[prior,prior+.11]
        use_rf=rf and conf[i]>.12
        last=np.flatnonzero(acc[max(0,i-7):i+1]<=40)
        if (use_rf or len(last)) and i>=12:
            j=max(0,i-7)+last[-1] if len(last) else i
            source=rp[i] if use_rf else pos[j]
            radius=4 if use_rf else max(6,min(16,acc[j]))
            cand=np.r_[cand,source+radius*(rnd(size=size)+1j*rnd(size=size))]
            ang=np.r_[ang,rng.uniform(-np.pi,np.pi,size)]
            stride=np.r_[stride,rng.uniform(.9,1.2,size)]
            cost=np.r_[cost,np.full(size,1.8 if use_rf else 2.5)]
        recent=np.arange(i,max(i-72,-1),-4)
        rot=stride*np.exp(1j*ang)
        track=cand[:,None]+rot[:,None]*(path[recent]-path[i])
        loc=track-origin
        a=np.rint(loc.real).astype(int);b=np.rint(loc.imag).astype(int)
        gap=grid[ix[recent],a.clip(0,grid.shape[1]-1),b.clip(0,grid.shape[2]-1)]
        cost+=.30*np.log1p((gap/3.3)**2).sum(1)+.5*((stride-1)/.15)**2
        if i<72:cost+=3*np.log1p((abs(cand-rot*path[i]-state['origin'])/3.5)**2)
        j=np.arange(max(i-71,0),i+1)
        valid=j[acc[j]<=45][::-5]
        if len(valid):
            gpath=cand[:,None]+rot[:,None]*(path[valid]-path[i])
            error=abs(gpath-pos[valid])/np.maximum(7,acc[valid])
            cost+=1.25*np.log1p(error**2).sum(1)
        if rf:
            use=recent[conf[recent]>.04];which=conf[recent]>.04
            error=abs(track[:,which]-rp[use])
            cost+=2.5*np.sum(conf[use]*np.log1p((error/5.5)**2),axis=1)
        # Resample within score basins, keeping some exploratory particles.
        cost-=cost.min()
        best=cost.argmin()
        w=np.exp(-.87*cost)
        close=abs(cand-cand[best])<6
        out[i]=(w[close]@cand[close])/w[close].sum()
        sample=np.exp(-.54*cost)
        take=np.r_[best,np.searchsorted(np.cumsum(sample),rng.random(keep-1)*sample.sum())]
        q=cand[take];angle=ang[take];scale=stride[take]
        prior=.25*cost[take]
    return np.c_[out.real,out.imag,fl]
