"""Online map posterior. Upper layers never receive route choices or reference fixes after t0."""
import numpy as np
from scipy.spatial import cKDTree
from .motion import DT,norm,predict
from .train import xy

def floor_track(obs,geo,start_level):
    levels=geo["levels"]
    heights=geo.get("heights",levels*geo["height"])
    index=np.argmin(abs(levels-start_level))
    if levels[index]!=start_level:raise ValueError("Unknown initial floor")
    p0=obs["p"][0]
    z=heights[index]; offset=0.
    out=[]
    for p in obs["p"][1:]:
        if np.isfinite(p):
            if not np.isfinite(p0):p0=p
            z=-8434.5*np.log(p/p0)+heights[np.argmin(abs(levels-start_level))]+offset
            nearest=np.argmin(abs(heights-z))
            if abs(heights[index]-z)>abs(heights[nearest]-z)+.42:index=nearest
            # Limit accumulated weather/thermal drift only around a plausible landing.
            if abs(heights[index]-z)<1.05:offset+=.005*(heights[index]-z)
        out.append((z,levels[index]))
    return np.array(out)

def fixes(raw,t,t0,origin):
    out=np.full((len(t),3),np.nan)
    gps=raw["GNSS"]
    if not len(gps):return out
    j=np.searchsorted(t,gps[:,0])
    ok=(j<len(t))&(gps[:,0]>t0)&(gps[:,3]>0)
    out[j[ok]]=np.c_[xy(gps[ok],origin),gps[ok,3]]
    return out

def resample(w,rng):
    idx=np.searchsorted(np.cumsum(w),(np.arange(len(w))+rng.random())/len(w))
    return idx.clip(max=len(w)-1)

def filter_path(sensors,obs,start,geo,model,*,seed=1214,count=512,sigma=2.0,gps=True,turn_scale=1.,speed=None,enhanced=False,attitude=False,vertical=None,fallback=None,linear=False):
    t0,_,_,f0=start
    pos0=xy(start[None],geo["origin"])[0]
    t=obs["t"]
    if vertical is None:vertical=floor_track(obs,geo,f0)
    if fallback and not np.isfinite(obs["p"][0]):
        from floors.model import infer,load_weights
        weights=load_weights(fallback)
        if linear:
            import json
            from .source import ROOT
            weights=json.loads((ROOT/'floors'/f'linear_{fallback}.json').read_text('utf8'))
        fl=infer(obs,f0,geo["levels"],weights)
        vertical=np.column_stack((np.interp(fl,geo["levels"],geo.get('heights',geo['levels']*geo['height'])),fl))
    if attitude:
        from .attitude import propagate
        obs={**obs,'turn':propagate(sensors,t0,t)}
    fix=fixes(sensors,t,t0,geo["origin"])
    tree=cKDTree(geo["xyz"]*[1,1,2.5 if enhanced else 1])
    if enhanced:
        points=geo.get("landmarks",geo["xyz"])
        junction=cKDTree(points*[1,1,3])
        turn_sum=0.; stopped=False
    rng=np.random.default_rng(seed)
    loc=np.tile(pos0,(count,1))
    scale=rng.normal(1,.08,count)
    bias=rng.normal(0,.002,count)
    bearing=np.arange(count)*2*np.pi/count
    w=np.full(count,1/count)
    path=[]; spread=[]; last_fix=-np.inf
    if speed is None:speed=predict(obs,model)
    for i,now in enumerate(t):
        dz,fl=vertical[i]
        rot=obs['turn'][i]*turn_scale
        angle=rot+bias*DT+rng.normal(0,.022+.06*abs(rot),count)
        a=bearing+.5*angle
        d=speed[i]*DT*scale.clip(.6,1.5)
        if enhanced:
            scale=.987*scale+.013
            bias*=.993
            angle+=rng.normal(0,.18*min(abs(rot),.5),count)
            d=speed[i]*DT*scale.clip(.75,1.25)
            a=bearing+.5*angle
        loc+=np.column_stack((np.cos(a),np.sin(a)))*(d*rng.normal(1,.12,count))[:,None]
        bearing+=angle
        dist,idx=tree.query(np.column_stack((loc,np.full(count,dz*(2.5 if enhanced else 1)))))
        # Robust spatial support for surveyed corridors. Unknown map area is not a wall.
        if enhanced:
            # Heavy tails retain alternative hallways, tolerate gaps between surveyed points.
            turn_sum=.68*turn_sum+rot
            moving=speed[i]>.36
            corner=abs(turn_sum)>.65
            w*=(1+(dist/sigma)**2)**(-.34 if moving else -.06)
            if corner or (not stopped and not moving):
                hit,which=junction.query(np.column_stack((loc,np.full(count,3*dz))))
                w*=.14+.86*np.exp(-.5*(hit/3.8)**2)
                turn_sum=0.
            stopped=not moving
        else:
            w*=.03+.97*np.exp(-.5*(dist/sigma)**2)
        if gps and now-last_fix>=4 and fix[i,2]<=50:
            diff=norm(loc-fix[i,:2])
            w*=.12+.88*np.exp(-.5*(diff/max(6,fix[i,2]))**2)
            last_fix=now
        w/=w.sum()
        mu=w@loc
        # In multimodal cases choose a dense cluster rather than a midpoint between corridors.
        if w@(norm(loc-mu)**2)>9:
            near=loc[resample(w,rng)[::max(1,count//16)]]
            score=np.exp(-.5*((near[:,None]-loc)**2).sum(2)/9)
            ww=score[(score@w).argmax()]*w
            mu=ww@loc/ww.sum()
        path.append([*mu,fl])
        spread.append(np.sqrt(w@(norm(loc-mu)**2)))
        if 1/(w@w)<count*.62:
            ix=resample(w,rng)
            loc=loc[ix]+rng.normal(0,.38 if enhanced else .07,(count,2))
            bearing=bearing[ix]+rng.normal(0,.055 if enhanced else .025,count)
            scale=scale[ix]+rng.normal(0,.012,count)
            bias=bias[ix]+rng.normal(0,.0002,count)
            w.fill(1/count)
    return np.array(path),np.array(spread)
