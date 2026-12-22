"""Use labels strictly after inference to diagnose why live corrections did not arrive."""
from collections import Counter
from pathlib import Path
import json
from threadpoolctl import threadpool_limits
import numpy as np
from passage_match import selection as pm
from .transfer_audit import coast
from .transfer_fusion import proposals
from .transfer_data import observe
from .importer import ROOT


def inspect(job):
    d=pm.load(pm.cache(job,'full'))
    b=pm.load(pm.final_file(job,'full'))
    s=b['screen']
    v=d['active']
    scans=observe(job,'full',d['start'][0])
    votes,_=proposals(job[0],scans,d['t'])
    raw=votes['augmented']
    r,f,ok=coast(raw,v)
    base=s[:,0]+1j*s[:,1]
    level=s[:,2]
    goal=b['target']
    with np.load(pm.source(job),allow_pickle=False) as z:
        y=z['POSI']
    idx,truth=pm.clock(d,y)
    counts=Counter()
    for j,p,t in zip(idx,truth,y[1:,3],strict=True):
        hit=level[j]==t and abs(base[j]-p)<=5.
        counts['baseline']+=int(hit)
        if hit:continue
        counts['miss']+=1
        if level[j]!=t:
            counts['wrong_floor']+=1
            continue
        counts['xy_only']+=1
        counts['late_display']+=int(abs(goal[j]-p)<=5.)
        if not (ok[j] and f[j]==t and abs(r[j]-p)<=5.):
            counts['no_repair_fix']+=1
            continue
        counts['radio_was_right']+=1
        counts['radio_late_display' if abs(goal[j]-p)<=5. else 'radio_wrong_goal']+=1
        counts['over_12m_from_goal']+=int(abs(r[j]-goal[j])>12.)
        counts['over_12m_from_screen']+=int(abs(r[j]-base[j])>12.)
        counts['within_2.5m_adjustment']+=int(abs(base[j]-p)<=7.5)
        counts['radio_3m']+=int(abs(r[j]-p)<=3.)
        counts['different_floor_input']+=int(d['prior'][j,2]!=t)
        counts['under_12m_and_same_input']+=int(abs(r[j]-goal[j])<=12 and d['prior'][j,2]==t)
        for sec in (1,2,3,5,8):
            start=max(0,j-2*sec)
            counts[f'even_perfect_cannot_catch_from_{sec}s']+=int(abs(base[start]-p)>5.+1.5*(j-start))
        k=np.arange(max(0,j-30),j+1)
        good=np.isfinite(raw[k,0])&(raw[k,0]==t)&(abs(r[k]+np.cumsum(v)[j]-np.cumsum(v)[k]-p)<=5.)
        counts['two_scans_correct_in_15s']+=int(good.sum()>=2)
    return counts


def main():
    totals=Counter()
    by_year={}
    for j in pm.jobs():
        c=inspect(j)
        totals.update(c)
        by_year.setdefault(j[0],Counter()).update(c)
    if (totals['baseline'],totals['miss'],totals['xy_only'])!=(628,63,51):
        raise ValueError('Unexpected baseline')
    print(dict(totals))
    (ROOT/'radio-reach.json').write_text(json.dumps(dict(overall=totals,sites=by_year),indent=2),'utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
