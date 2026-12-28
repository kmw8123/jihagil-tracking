"""Scoring only after the complete path arrays have been sealed."""
from collections import Counter
import numpy as np
from unseen_site.metrics import score
from ..pressure_lead.metrics import summary


def damage(a,b):
    out=Counter()
    af=(a[:,0]<=5)&(a[:,1]==1)
    bf=(b[:,0]<=5)&(b[:,1]==1)
    for rad in (3,5):
        out[f'horizontal_lost_{rad}']=int(sum((a[:,0]<=rad)&(b[:,0]>rad)&np.isfinite(b[:,0])))
        out[f'horizontal_gained_{rad}']=int(sum((a[:,0]>rad)&(b[:,0]<=rad)&np.isfinite(a[:,0])))
    lost=af&~bf
    finite=np.isfinite(b[:,0])
    out['previous_hit_lost']=int(lost.sum())
    out['missing']=int(sum(lost&~finite))
    out['only_floor']=int(sum(lost&finite&(b[:,0]<=5)))
    out['only_xy']=int(sum(lost&finite&(b[:,1]>0)))
    out['both']=int(sum(lost&finite&(b[:,0]>5)&(b[:,1]==0)))
    assert out['previous_hit_lost']==sum(out[k] for k in ('missing','only_floor','only_xy','both'))
    return out


def evaluate(rows):
    original=[(t,paths,y) for t,paths,y in rows]
    data=summary(original)
    series={k:[] for k in data}
    position=Counter()
    for t,paths,y in rows:
        for k,path in paths.items():
            series[k].append(score(t,path,y))
            a=paths['base']
            valid=np.isfinite(a).all(1)&np.isfinite(path).all(1)
            position[k]+=int(sum(np.linalg.norm(path[valid,:2]-a[valid,:2],axis=1)>1e-7))
    ref=np.vstack(series['base'])
    for k,value in data.items():
        s=np.vstack(series[k])
        value['damage']=dict(damage(ref,s))
        value['different_xy_ticks']=position[k]
    return data


def eligible(s):
    def quality(x):
        d=x['dynamics']
        return x['metrics']['floor'],x['metrics']['hit5'],-d.get('same_changed',0)
    baseline=quality(s['base'])
    return {k:all(a>=b for a,b in zip(quality(s[k]),baseline,strict=True)) for k in ('split','guarded')}
