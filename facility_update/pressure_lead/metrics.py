"""Marker-based diagnostics only. No interpolation of a transition instant."""
from collections import Counter
import numpy as np
from unseen_site.metrics import score,stats


def events(t,path,y,m):
    c=Counter()
    idx=t.searchsorted(y[:,0],side='right')-1
    good=np.isfinite(m[:,0])
    shown=np.r_[y[0,3],np.where(good,path[idx[1:],2],np.nan)]
    floor=path[:,2].copy()
    floor[~np.isfinite(path).all(1)]=np.nan
    observed=np.r_[y[0,3],floor[np.isfinite(floor)]]
    c['all_tick_changes']=int(np.count_nonzero(np.diff(observed)))
    c['missing_ticks']=int((~np.isfinite(floor)).sum())
    c['abs_floor_error']=int(np.nansum(abs(shown[1:]-y[1:,3])))
    for i,(truth,estimated) in enumerate(zip(np.diff(y[:,3]),np.diff(shown),strict=True)):
        kind='up' if truth>0 else 'down' if truth<0 else 'same'
        verdict=('missing' if not np.isfinite(estimated) else 'direction_ok'
                 if np.sign(estimated)==np.sign(truth) else 'changed' if not truth
                 else 'held' if not estimated else 'reversed')
        c[kind]+=1
        c[kind+'_'+verdict]+=1
        correct=int(m[i,1])
        c[kind+'_floor']+=correct
        segment=floor[idx[i]+1:idx[i+1]+1]
        values=np.r_[shown[i],segment]
        changes=np.count_nonzero(np.diff(values[np.isfinite(values)]))
        c[kind+'_any_switch']+=int(changes>0)
        c[kind+'_multiple_switches']+=int(changes>1)
        if truth:
            c['first_floor']+=correct
            c['first_direction']+=int(verdict=='direction_ok')
            c['first_exact_delta']+=int(estimated==truth)
            c['first_target_seen_then_lost']+=int(not correct and (segment==y[i+1,3]).any())
            c['first_single']+=int(abs(truth)==1)
            c['first_single_floor']+=int(abs(truth)==1 and correct)
            c['first_single_direction']+=int(abs(truth)==1 and verdict=='direction_ok')
        else:
            c['stable_truth_returned']+=int(changes>0 and estimated==0)
    return c


def summary(rows):
    """Input list of (times, outputs, labels) in the same order for all arms."""
    scores={}
    ref=None
    for k in rows[0][1]:
        data=[]
        diagnostics=Counter()
        for t,paths,y in rows:
            s=score(t,paths[k],y)
            data.append(s)
            diagnostics.update(events(t,paths[k],y,s))
        allpts=np.vstack(data)
        if ref is None:ref=allpts
        hit=lambda m:np.c_[m[:,1]>0,(m[:,1]>0)&(m[:,0]<=5),
                        (m[:,1]>0)&(m[:,2]>0)]
        gain=(hit(allpts)&~hit(ref)).sum(axis=0)
        loss=(~hit(allpts)&hit(ref)).sum(axis=0)
        paired={name:dict(gained=int(a),lost=int(b)) for name,a,b in
                zip(('floor','hit5','first_floor'),gain,loss,strict=True)}
        scores[k]=dict(metrics=stats(data),dynamics=dict(diagnostics),against_base=paired)
    return scores


def choose(scores):
    def rank(k):
        m=scores[k]
        e=m['dynamics']
        return (m['metrics']['floor'],e['first_floor'],e['first_direction'],
               e.get('same_direction_ok',0),-e['all_tick_changes'])
    return max(('base','strict','sensitive'),key=rank),max(('strict','sensitive'),key=rank)
