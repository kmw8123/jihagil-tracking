"""Boundary-tapered direction extension of the frozen paired.bridge filter."""
from paired.landings import correction
from .map import parallel
from tracking.filter import resample
from recovery.beam import raster
import numpy as np

def locate(d,g,links,start_level,*,atlas=None, steer=False,conf=.4,count=320,limit=16.,reset=.0,travel=.65):
    rng=np.random.default_rng(506)
    floor=d['floor']
    grid,lo=raster(g)
    idx=np.searchsorted(g['levels'],floor)
    p=np.full(count,d['ref'],complex)
    # A broad component lets the map still support other phone poses.
    spread=np.where(np.arange(count)%4==3,np.pi,.36)
    angle=np.angle(d['az'][0])+rng.normal(0,spread)
    if abs(d['az'][0])<.002:angle=np.linspace(-np.pi,np.pi,count,endpoint=False)
    scale=1+rng.normal(0,.10,count)
    w=np.ones(count)/count
    out=np.empty(len(idx),complex)
    last=-np.inf
    v=d['old']*.5
    level=start_level;candidate=None;since=0;transfer=None;links_used=0
    history=np.zeros(len(idx),complex)
    unlocked=-1
    for i,t in enumerate(d['t']):
        amount=abs(v[i])
        angle+=rng.normal(0,.015+.043*abs(d['turn'][i]),count)
        scale=np.clip(scale*.991+.009+rng.normal(0,.011,count),.68,1.34)
        hd=d['gyro'][i]*np.exp(1j*angle)
        if floor[i]!=level:unlocked=i+7
        gain=0.
        if atlas is not None and i>unlocked and amount>.18:
            yaw=np.sum(abs(d['turn'][max(0,i-3):i+1]))
            gain=min(1.,amount/.50)/(1.+(yaw/.52)**2)
            old=p-lo
            cx=np.rint(old.real).astype(int).clip(0,grid.shape[1]-1)
            cy=np.rint(old.imag).astype(int).clip(0,grid.shape[2]-1)
            cost,delta=parallel(atlas,idx[i],cx,cy,hd)
            fade=np.clip((6.-grid[idx[i],cx,cy])/4.,0.,1.)
            w*=(1+cost)**(-.26*gain*fade)
            w/=w.sum()
            if steer:
                strength=.65*gain*fade*np.exp(-.5*(delta/.45)**2)/(1.+cost*.3)
                hd=hd*np.exp(1j*strength*delta)
        if atlas is None or not (steer and gain):
            p+=v[i]*d['gyro'][i]*np.exp(1j*angle)*scale*rng.normal(1,.13,count)
        else:p+=v[i]*hd*scale*rng.normal(1,.13,count)
        history[i]=w@p
        if floor[i]!=level:
            if floor[i]!=candidate:candidate=floor[i];since=i
            if i-since>=1:
                link=correction(history,i,links.get((level,candidate)),limit)
                level=candidate;candidate=None;transfer=None
                if link is not None:
                    links_used+=1
                    src,dst,sec=link
                    transfer=(i,max(2,int(travel*sec)),src,dst)
                    if reset>0 and abs(d['az'][i])>.1:
                        # Reintroduce independent bearings if the prior corridor has collapsed.
                        m=int(count*reset)
                        angle[:m]=np.angle(d['az'][i])+rng.normal(0,.45,m)
                        scale[:m]=1+rng.normal(0,.08,m)
        else:candidate=None
        if transfer is not None:
            begin,span,src,dst=transfer
            frac=.5+.5*min(1.,(i-begin)/span)
            target=src+(dst-src)*frac
            if i==begin:
                p=target+.12*(p-history[i])+rng.normal(0,1.6,count)+1j*rng.normal(0,1.6,count)
                w.fill(1/count)
            else:
                p+=(target-w@p)*.45
            w*=1/(1+(abs(p-target)/3.3)**2)
            if i-begin>=span:transfer=None
        q=p-lo
        x=np.rint(q.real).astype(int).clip(0,grid.shape[1]-1)
        y=np.rint(q.imag).astype(int).clip(0,grid.shape[2]-1)
        gap=grid[idx[i],x,y]
        w*=(1+(gap/2.7)**2)**(-.35 if amount>.18 else -.025)
        if i%4==0 and amount>.15:
            delta=np.angle(d['az'][i]*np.exp(-1j*angle))
            reliability=min(1.,abs(d['az'][i])/.5)
            w*=(1+(delta/.44)**2)**(-conf*reliability)
        gx,gy,r=d['gps'][i]
        if r<=50 and t-last>=3:
            w*=(1+(abs(p-complex(gx,gy))/max(7,r))**2)**(-1.0)
            last=t
        w/=w.sum()
        out[i]=w@p
        if 1/(w@w)<.52*count:
            take=resample(w,rng)
            p=p[take]+rng.normal(0,.24,count)+1j*rng.normal(0,.24,count)
            angle=angle[take]+rng.normal(0,.056,count)
            scale=scale[take]+rng.normal(0,.018,count)
            w.fill(1/count)
    result=np.c_[out.real,out.imag,floor]
    result[~d['valid']]=np.nan
    return result,links_used
