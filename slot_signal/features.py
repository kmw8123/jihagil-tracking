"""Short radio history indexed by anonymous stable source slots. Times in seconds."""
import numpy as np


def dictionary(packets):
    # Repeated sessions only. A transient phone or one-off observation carries no weight.
    k=max((a['source'].max(initial=-1) for a in packets),default=-1)+1
    if k==0:return np.empty(0,int)
    coverage=np.zeros(k,int)
    energy=np.zeros(k)
    kinds=np.zeros(k,int)
    for a in packets:
        slots=a['source']
        power=np.maximum(0.,a['db']+100)*np.exp(-a['age']/5.)
        score=np.zeros(k)
        np.maximum.at(score,slots,power)
        coverage+=(score>0.)
        energy+=score**2
        kinds[slots]=a['kind']
    selected=[]
    for kind,limit in ((0,192),(1,128)):
        ok=(kinds==kind)&(coverage>=3)
        rank=np.argsort(-energy,kind='stable')
        selected.extend(rank[ok[rank]][:limit])
    return np.array(selected,int)


def events(a,t,keys):
    t=np.asarray(t,float)
    if not len(t) or not np.isfinite(t).all() or not np.allclose(np.diff(t),.5,atol=1.e-5):
        raise ValueError('Irregular radio clock')
    n=len(t)
    entry=np.zeros((n,len(keys)),np.float32)
    if len(keys) and len(a['time']):
        # Group only callbacks from the current half second, never use later packets.
        slot=a['source']
        if np.any(slot<0) or np.any(keys<0):raise ValueError('Negative slot')
        order=keys.argsort()
        pos=keys[order].searchsorted(slot).clip(0,len(keys)-1)
        axis=order[pos]
        i=t.searchsorted(a['time'])
        keep=(i<n)&(a['time']>t[0]-.5)&(slot==keys[axis])
        power=np.maximum(0.,a['db']+104.)*np.exp(-a['age']/5.)
        np.maximum.at(entry,(i[keep],axis[keep]),power[keep])
    return entry


def context(entry):
    # Recent peak by slot, plus its 8 s average. No interpolation between scans.
    if entry.ndim!=2 or not np.isfinite(entry).all() or np.any(entry<0):
        raise ValueError('Malformed observations')
    x=np.zeros_like(entry,dtype=float)
    for lag in range(min(len(x),6)):
        np.maximum(x[lag:],entry[:len(x)-lag]*np.exp(-lag/12.),out=x[lag:])
    c=np.cumsum(np.vstack([np.zeros((1,x.shape[1])),x]),axis=0)
    j=np.arange(1,len(x)+1)
    mean=(c[j]-c[(j-16).clip(0)])/np.minimum(j,16)[:,None]
    usable=np.sum(x>=7.,axis=1)>=2
    return np.column_stack([x,mean]).astype('f4'),usable
