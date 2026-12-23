"""Post-hoc candidate coverage with matched counts. Never feeds back into tracking."""
from collections import Counter,defaultdict
import numpy as np
from future_risk.diagnose import what_if
from history_rank.estimator import coord
from tracking.train import xy
from . import check,features as ft


def groups(data,j):
    p=data['points'][j]
    mask=data['valid'][j]
    first=p[:ft.BASE][mask[:ft.BASE]]
    extra=p[ft.BASE:][mask[ft.BASE:]]
    near=data['near'][j][data['near_ok'][j]]
    n=min(len(extra),len(near))
    return dict(original=first,extra=extra,paired=extra[:n],near=near[:n])


def opportunity(options,loc,v,j,k,truth):
    stats=Counter(eligible=1)
    for name,candidates in options.items():
        stats[name+'_count']=len(candidates)
        stats[name+'_any']=int(len(candidates)>0)
        hit=what_if(candidates,loc,v,j,k,truth)
        stats[name]=int(hit.any())
        if j==k:
            stats[name+'_direct']=int((abs(candidates-truth)<=5.).any())
    for key in ('extra','paired','near'):
        stats[key+'_added']=int(bool(stats[key]) and not stats['original'])
        if j==k:
            stats[key+'_added_direct']=int(bool(stats[key+'_direct']) and not stats['original_direct'])
    return stats


def analyze(result,t,origin,y,previous,data,v,begin,errors,paths):
    actual=xy(y[1:],origin)
    clock=t.searchsorted(y[1:,0],side='right')-1
    check((clock>=0).all() and (y[1:,0]-t[clock]<=.501).all(),'Bad time')
    where='multi' if errors[:,2].any() else 'single'
    for i,k in enumerate(clock):
        if errors[i,1]!=1 or errors[i,0]<=5.:
            continue
        for lag in (0,4,8):
            j=k-lag*2
            counts=result[where][str(lag)]
            counts.update(n=1,rescued=int(paths['arc'][i,0]<=5.))
            if j<=0 or j<begin[k] or not np.isfinite(previous[j-1]).all():
                continue
            options=groups(data,j)
            counts.update(opportunity(options,coord(previous),v,j,k,complex(*actual[i])))
