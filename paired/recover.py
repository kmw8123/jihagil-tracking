"""Causal recovery of the floor belief from a floor-neutral track, or optional radio."""
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from scipy.spatial import cKDTree
from floorflow.v3 import infer
from multifloor_heading.track import locate as baseline
from .cache import HERE,dump,record,slots,load_geo
from .landings import connections
from .compare import xy_options
from .score import groups,collect
from .bridge import locate

def evidence(d,g,links):
    # First pass ignores the floor classifier completely. Otherwise a bad
    # previous choice makes its own geometry look like independent evidence.
    flat=g['xyz'].copy()
    flat[:,2]=0
    merged=dict(xyz=flat,levels=np.array([0.]),height=g['height'])
    path=baseline({**d,'floor':np.zeros_like(d['floor'])},merged,conf=.4,learned=False)
    ok=np.isfinite(path[:,0])
    p=np.where(ok[:,None],path[:,:2],0.)
    heights=g.get('heights',g['levels']*g['height'])
    gaps=np.stack([cKDTree(g['xyz'][abs(g['xyz'][:,2]-h)<=1.8,:2]).query(p)[0] for h in heights],axis=1)
    # Sparse support, not an architectural barrier.
    ll=-np.log1p((gaps/4.)**2)
    ll[~ok | (gaps.min(1)>7) | (d['old']<.18)]=0
    portals=np.full((len(ok),len(heights),len(heights)),1e6)
    for (a,b),refs in links.items():
        i,j=np.searchsorted(g['levels'],[a,b])
        portals[:,i,j]=cKDTree([(u.real,u.imag) for u,v,t in refs]).query(p)[0]
    portals[~ok]=1e6
    return ll,portals

def recover(proposal,levels,ll,portals,*,weight,reach=13.,radio=None):
    # Each half second, allow weak exchanges between hypotheses near a portal.
    # No hard reset to previous ground truth at any reference.
    n=len(levels)
    belief=np.eye(n)[np.searchsorted(levels,proposal[0])]
    current=int(belief.argmax())
    out=np.empty_like(proposal)
    emissions=np.exp(weight*(ll-ll.max(axis=1,keepdims=True)))
    rates=.012*np.exp(-.5*(portals/reach)**2)
    if radio is not None:
        # Blend evidence slowly to avoid treating repeated scan callbacks as independent.
        valid=np.isfinite(radio).all(1)
        r=np.maximum(.025,radio[valid])
        emissions[valid]*=(r/r.max(axis=1,keepdims=True))**.10
    last=-1000
    for i,y in enumerate(proposal):
        if i and y!=proposal[i-1]:
            sign=int(np.sign(y-proposal[i-1]))
            next_floor=np.clip(np.arange(n)+sign,0,n-1)
            choose=.86*np.exp(-.5*(portals[i,np.arange(n),next_floor]/(reach*1.8))**2)
            belief=belief*(1-choose)+np.bincount(next_floor,belief*choose,minlength=n)
        step=rates[i]
        belief=(1-step.sum(1))*belief+belief@step
        if radio is not None:belief=.998*belief+.002/n
        belief*=emissions[i]
        belief/=belief.sum()
        j=int(np.argmax(belief))
        if j!=current and belief[j]>.65 and i-last>=24:
            current=j
            last=i
        out[i]=levels[current]
    return out

MAP={'soft':dict(weight=.05),'medium':dict(weight=.15),'broad':dict(weight=.08,reach=25.)}
def setup(job):
    x=record(job)
    r,o,d,s,a,b=x
    g=load_geo(job[0])
    links=connections(job[0])
    f=infer(r,o,s,g,a)
    return x,g,links,f,evidence(d,g,links)

def tracks(job,x,g,links,choices):
    r,o,d,s,a,b=x
    seen={}
    paths={}
    for k,fl in choices.items():
        key=fl.tobytes()
        if key not in seen:
            seen[key]=locate({**d,'floor':fl},g,links,s[3],**xy_options())[0]
        paths[k]=seen[key]
    return list(groups(job,x,paths))

def one(job):
    x,g,links,f,ev=setup(job)
    choices=dict(base=x[2]['floor'],v3=f)
    for k,kw in MAP.items():
        choices[k]=recover(f,g['levels'],*ev,**kw)
    return tracks(job,x,g,links,choices)

def jobs(part):
    return [j for j in slots(part) if j[0]=='2022' and not np.isfinite(record(j)[1]['p'][0])]

def report(rows):
    data=collect(rows)
    result={k:{name:{key:s[key] for key in ['references','floor_count','xy_count','pass5','pass3','median_m']}
        for name,s in v.items() if name in ('all','change','stable')} for k,v in data.items()}
    for k,v in result.items():print(k,v['all'],v['change']['floor_count'])
    best=max(result,key=lambda k:(result[k]['all']['floor_count'],result[k]['change']['floor_count'],
        result[k]['all']['pass5'],result[k]['all']['pass3']))
    print('selected',best)
    return dict(scores=result,selected=best)

if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=4) as pool:
        res=report(pool.map(one,jobs('validation')))
    dump(HERE/'map_validation.json',res)
