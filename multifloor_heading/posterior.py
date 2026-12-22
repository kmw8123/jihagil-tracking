"""Development: infer one state from the full RF likelihood, recent motion and floor evidence.
Uses the same three private training fingerprint models as signalstudy.
"""
from pathlib import Path
from functools import lru_cache
import numpy as np
from tracking.source import ROOT,LOCAL,dump
from tracking.train import xy
from tracking.evaluate import evaluate,metrics
from .track import channels,load_geo

@lru_cache(None)
def sites(year):
    folder=LOCAL/year/'signalstudy'
    points=[]
    for name in sorted(folder.glob('train-*.npz')):
        with np.load(name) as f:points.append(f['points'])
    return np.unique(np.vstack(points),axis=0)

def normalize(z):
    q=np.exp(z-z.max(1,keepdims=True))
    return q/q.sum(1,keepdims=True)

def center(w,points):
    dist=abs(points[:,None]-points)
    mass=w@(dist<=4.95)
    peak=(mass+.08*w).argmax(1)
    inner=w*(dist[peak,:]<=4.95)
    return (inner@points)/inner.sum(1)

def decode(logit,xyz,valid,baro,level,travelled,bearing,quality):
    """All inputs at i derive from sensor callbacks received no later than i."""
    pts=xyz[:,0]+1j*xyz[:,1]
    levels=xyz[:,2]
    prob=normalize(logit)
    baselevel=levels[prob.argmax(1)]
    anchor=center(prob*(levels==baselevel[:,None]),pts)
    t=np.arange(len(logit))
    distance=np.zeros_like(logit,dtype=float)
    direction=np.zeros_like(distance)
    floors=np.zeros_like(distance)
    # Delayed radio evidence is used only AFTER it arrives.
    for lag,scale in ((3,.6),(8,.75),(16,.7),(28,.45),(44,.3)):
        j=np.maximum(0,t-lag)
        ready=(t>=lag)&valid[j]
        v=(travelled-travelled[j])*np.exp(1j*np.angle(bearing))
        noise=3.5+abs(v)*.19+.035*lag
        w=(ready*scale*(np.minimum(1,quality[j]/.65)))[:,None]
        r=pts[None,:]-anchor[j,None]
        distance+=w*np.log1p(((abs(r)-abs(v[:,None]))/noise[:,None])**2)
        direction+=w*np.log1p((abs(r-v[:,None])/noise[:,None])**2)
        floors+=w*(levels!=baselevel[j,None])
    # A barometer or the learned inertial floor state is a soft observation.
    altitude=(3.8 if baro else .4)*(level[:,None]!=levels)
    costs={'raw':0.,'floor':altitude,'distance':altitude+1.4*distance+.25*floors,
           'heading':altitude+.65*distance+.85*direction+.25*floors}
    estimates={}
    for k,cost in costs.items():
        w=normalize(logit-cost)
        total=np.column_stack([w[:,levels==l].sum(1) for l in np.unique(levels)])
        f=np.unique(levels)[total.argmax(1)]
        place=center(w*(levels==f[:,None]),pts)
        out=np.c_[place.real,place.imag,f]
        out[~valid]=np.nan
        estimates[k]=out
    return estimates

def one(year,name,g):
    folder=LOCAL/year
    def read(k):
        with np.load(folder/k/(name+'.npz')) as f:return dict(f)
    r=read("validation"); y=r.pop('POSI')
    o=read('features')
    d=channels(r,o,y[0],g,read('ahrs')['a'])
    with np.load(folder/'train/train-000.npz') as z:origin=z['POSI'][0]
    xyz=sites(year).copy()
    xyz[:,0]*=np.cos(np.deg2rad(g['origin'][0]))/np.cos(np.deg2rad(origin[1]))
    xyz[:,:2]+=xy(origin[None],g['origin'])[0]
    with np.load(folder/'signalstudy'/('pred-'+name.split('-')[-1]+'.npz')) as f:
        t=f['t'];j=np.searchsorted(t,o['t'],side='right')-1
        valid=(j>=0)&(o['t']-t[j]<=.501)&(f['quality'][j]>1e-6)&d['valid']
        j=j.clip(0,len(t)-1)
        logit=(8*f['kernel'][j]+10*f['proto'][j]).astype(float)
        q=f['quality'][j];logit[~valid]=0.;q[~valid]=0.
    path=np.cumsum(.5*d['old']*d['gyro'])
    estimates=decode(logit,xyz,valid,np.isfinite(o['p'][0]),d['floor'],path,d['az'],q)
    return {k:evaluate(o['t'],p,y,g['origin']) for k,p in estimates.items()}

def main():
    from collections import defaultdict
    allerr=defaultdict(list);report={}
    for year,n in [('2020',13),('2022',24),('2025',2)]:
        g=load_geo(year)
        per=defaultdict(list)
        for i in range(n):
            for k,e in one(year,f'validation-{i:03}',g).items():
                per[k].append(e);allerr[k].append(e)
        report[year]={k:metrics(np.vstack(v)) for k,v in per.items()}
        print(year,{k:v['joint'] for k,v in report[year].items()},flush=True)
    result={k:metrics(np.vstack(v)) for k,v in allerr.items()}
    selected=max(result,key=lambda k:(result[k]['joint'],result[k]['joint_3m_pct']))
    print(selected,result[selected])
    dump(Path(__file__).with_name('radio_development.json'),dict(venues=report,all=result,selected=selected))
if __name__=='__main__':main()
