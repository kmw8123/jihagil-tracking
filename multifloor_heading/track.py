"""Online inertial route hypotheses on surveyed IPIN route clouds."""
import json
import numpy as np
from scipy.signal import lfilter
from arbitration.build import geometry
from compass.features import observe
from compass.train import predict as velocity
from tracking.filter import fixes,xy,resample
from tracking.motion import predict
from tracking.attitude import propagate
from tracking.source import ROOT,LOCAL
from recovery.beam import raster
from recovery.refresh import deduplicate
from recovery.guard import guarded
from floors.model import infer

def load_geo(year):
    g=geometry(year)
    if year=='2019':
        h=np.load(LOCAL/year/'elev.npz')['heights']
        for key in ('xyz','landmarks'):
            g[key][:,2]=np.interp(g[key][:,2]/g['height'],g['levels'],h)
        g['heights']=h
    return g

def channels(raw,o,start,g,a):
    # Sensor channel only. No access to the other positions.
    speed_net=dict(np.load(ROOT/'models/ipin2025/speed.npz'))
    vnet=dict(np.load(ROOT/'compass/velocity.npz'))
    weights=json.loads((ROOT/'floors/linear_2022.json').read_text())
    ref=complex(*xy(start[None],g['origin'])[0])
    t=o['t'];turn=propagate(raw,start[0],t)
    x,absolute,conf=observe(a,{**o,'turn':turn})
    gyro=np.exp(1j*(np.cumsum(turn)-turn*.5))
    compass=absolute*gyro.conj()
    offset=lfilter([.018],[1.,-.982],compass*conf)
    floor=(guarded(o,g,start[3])[:,1] if np.isfinite(o['p'][0])
           else infer(o,start[3],g['levels'],weights))
    gnss=deduplicate(raw['GNSS'],t,start[0])
    gps=fixes({'GNSS':gnss},t,start[0],g['origin'])
    vel=velocity(x,vnet)
    speed=predict(o,speed_net)
    return dict(t=t,ref=ref,floor=floor,gps=gps,gyro=gyro,turn=turn,az=offset,
                old=speed,new=np.where(o['valid'],vel,0),valid=o['valid'])

def locate(d,g,conf=.4,learned=True,count=320):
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
    if learned:v=.5*(.65*d['old']+.35*d['new'])
    for i,t in enumerate(d['t']):
        amount=abs(v[i])
        angle+=rng.normal(0,.015+.043*abs(d['turn'][i]),count)
        scale=np.clip(scale*.991+.009+rng.normal(0,.011,count),.68,1.34)
        p+=v[i]*d['gyro'][i]*np.exp(1j*angle)*scale*rng.normal(1,.13,count)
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
    return result
