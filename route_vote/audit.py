"""Oracle diagnostics on previously seen development marks, never used for inference."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from motion_bank.model import LAG
from walking_signal.validate import asset,predfile,mode,local,display,source
from walking_signal.screen import smooth
from fix_trust.validate import dest
from .prepare import ROOT,HERE,VAL,YEARS,load,verify,checksum,xy


def record(job):
    raw=load(dest(job))
    d=mode(raw,'field')
    d['prior']=np.c_[raw['plain'][:,:2],raw['prior'][:,2]]
    prob=load(predfile(job))['combined']
    pts=asset(job[0],'combined')[1]
    return d,pts,prob


def clock(d,y):
    t=d['t']
    i=t.searchsorted(y[1:,0],side='right')-1
    if (i<0).any() or (y[1:,0]-t[i]>.501).any():raise ValueError('Clock mismatch')
    q=xy(y[1:],d['origin'])
    return i,q[:,0]+1j*q[:,1]


def state(d,pts,p,k):
    path=d['prior']
    levels=path[:,2]
    z=np.where(np.isfinite(path).all(1),path[:,0]+1j*path[:,1],0j)
    valid=np.isfinite(path).all(1)
    reset=~valid|np.r_[True,(levels[1:]!=levels[:-1])|~valid[:-1]]
    start=np.maximum.accumulate(np.where(reset,np.arange(len(p)),0))
    q=p*(levels[:,None]==pts[:,2])*valid[:,None]
    order=np.argsort(-q,axis=1,kind='stable')[:,:k]
    pos=(pts[:,0]+1j*pts[:,1])[order]
    mass=np.take_along_axis(q,order,axis=1)
    changed=np.r_[True,np.max(abs(np.diff(q,axis=0)),axis=1)>1.e-7]
    stamp=np.maximum.accumulate(np.where(changed|reset,np.arange(len(p)),0))
    return dict(z=z,level=levels,ok=valid,start=start,stamp=stamp,cum=np.cumsum(d['v']),
        length=np.cumsum(abs(d['v'])),pos=pos,mass=mass,total=q.sum(1),gini=(q*q).sum(1))


def history(s,i,lags):
    j=i[:,None]-lags
    used=j>=s['start'][i,None]
    j=np.maximum(j,0)
    stamps=s['stamp'][j]
    used[:,1:] &= stamps[:,1:]!=stamps[:,:-1]
    w=s['mass'][j]*used[:,:,None]
    motion=s['cum'][i,None]-s['cum'][j]
    walk=s['length'][i,None]-s['length'][j]
    pts=s['pos'][j]+motion[:,:,None]
    return pts,w,motion,walk,used


def measure(job):
    d,pts,p=record(job)
    z=local(d,pts,p)
    out=smooth(d,display(d,z,True))
    s=state(d,pts,p,10)
    with np.load(source(job),allow_pickle=False) as f:y=f['POSI']
    i,true=clock(d,y)
    valid=out[i,2]==y[1:,3]
    hit=valid&(abs(out[i,0]+1j*out[i,1]-true)<=5.)
    miss=valid&~hit
    uncapped=abs(z[i]-true)<=5.
    original=abs(s['z'][i]-true)<=5.
    raw=s['pos'][i]
    now=(abs(raw-true[:,None])<=5.)&(s['mass'][i]>0)
    dist=abs(pts[None,:,0]+1j*pts[None,:,1]-true[:,None])
    onsite=((dist<=5.)&(pts[None,:,2]==s['level'][i,None])).any(1)
    cover={}
    for name,lag in [('sampled',LAG),('dense',np.arange(61))]:
        loc,w,_,_,_=history(s,i,lag)
        close=(abs(loc-true[:,None,None])<=5.)&(w>0)
        for k in (1,3,6,10):cover[name+str(k)]=close[:,:,:k].any((1,2))
    raw3=now[:,:3].any(1)
    at=cover['sampled3']
    masks=dict(wrong_level=~valid,display_hit=hit,postprocess=miss&uncapped,
               base_only=miss&~uncapped&original&~at,with_current=miss&~uncapped&raw3,
               with_past=miss&~uncapped&~raw3&at,
               absent=miss&~uncapped&~original&~at)
    if not (np.stack(list(masks.values())).sum(0)==1).all():raise ValueError('Non-exclusive counts')
    extra=dict(top1_now=now[:,0],top3_now=raw3,top10_now=now.any(1),grid_covers=onsite,
               correct_base=original,correct_unbounded=uncapped,**cover)
    def count(mask):
        result={k:int((v&mask).sum()) for k,v in masks.items()}
        result['xy_miss']={k:int((mask&miss&v).sum()) for k,v in extra.items()}
        result['not_present']={k:int((mask&masks['absent']&v).sum()) for k,v in extra.items()}
        result['n']=int(mask.sum())
        return result
    changed=y[1:,3]!=y[:-1,3]
    return job[0],dict(all=count(np.ones(len(i),bool)),changed=count(changed),stable=count(~changed))


def total(rows):
    if isinstance(rows[0],dict):return {k:total([r[k] for r in rows]) for k in rows[0]}
    return sum(rows)


def jobs():
    return [(y,'validation',i) for y in YEARS for i in range(VAL[y])]


if __name__=='__main__':
    old=json.loads((ROOT/'walking_signal/factor.json').read_text('utf8'))['scores']
    with ProcessPoolExecutor(max_workers=2) as pool:rows=list(pool.map(measure,jobs()))
    data={}
    for yr in ('all',*YEARS):
        stats=total([z for y,z in rows if yr in ('all',y)])
        assert stats['all']['display_hit']==old[yr]['floor_input']['pass5']
        assert stats['all']['wrong_level']==old[yr]['floor_input']['references']-old[yr]['floor_input']['floor_count']
        data[yr]=stats
    verify(HERE/'audit.json',data)
    print(data['all']['all'],flush=True)
