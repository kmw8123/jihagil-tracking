"""Audit repeated assessments and reception before and after WLAN preprocessing."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from aihub71420.transfer_data import current_ticks,target
from track_pool import score,follow,gaps
from track_pool.score import ctl,verified,MODES
from signal_match.score import seq,known
from .collect import OUT,HERE,hashfile,save,manifest,get,pm


def group_ids(items):
    keys={}
    return np.array([keys.setdefault(k,len(keys)) for k in items])


def average(u,items):
    g=group_ids(items)
    count=np.bincount(g)
    passed=np.bincount(g,weights=u)
    rates=passed/count
    return dict(groups=len(count),hits=int(passed.sum()),mean_pct=round(100.*rates.mean(),4),
                min_pct=round(100.*rates.min(),4),above95=int((rates>=.95).sum()),
                perfect=int((passed==count).sum()))


def details(job,d,w,y):
    i,q=pm.clock(d,y)
    ids=seq(y)
    surveyed=known(job[0])[0]
    z=np.cumsum(abs(w['active']))
    moved=z[i]-z[(i-4).clip(0)]
    return dict(place=[(job[0],u) for u in ids[1:]],site=[job[0]]*len(i),
                unfamiliar=[p not in surveyed for p in ids[1:]],
                late=(i>=len(w['screen'])/2).tolist(),walking=(moved>=1.).tolist(),
                changed=(y[1:,3]!=y[:-1,3]).tolist())


def aggregate(rows,people):
    sites=[u for p in people for u in p['site']]
    places=[u for p in people for u in p['place']]
    groups=[code for code,r in rows for _ in r['baseline']]
    sub={key:np.array([a for p in people for a in p[key]]) for key in ('unfamiliar','late','walking','changed')}
    for yr in sorted(set(sites)):
        sub[yr]=np.array(sites)==yr
    summary={}
    for name in rows[0][1]:
        t=np.vstack([r[name] for code,r in rows])
        hits=t[:,1].astype(bool)
        missed=t[:,2].astype(bool)&~hits
        def counts(mask):
            return dict(count=int(mask.sum()),place_count=len(set(k for k,b in zip(places,mask,strict=True) if b)),
                        pass5=int(hits[mask].sum()),wrong_xy_only=int(missed[mask].sum()))
        m=dict(places=average(hits,places),routes=average(hits,groups),
               xy_only=counts(missed),subsets={k:counts(v) for k,v in sub.items()})
        m['xy_error_bands']=np.histogram(t[missed,6],bins=[5,6,7,8,10,15,20,np.inf])[0].tolist()
        summary[name]=m
    return summary


def mask(t,events):
    a=np.full((len(t),4),np.nan)
    rows,_=current_ticks(t,np.unique(events))
    a[rows,3]=0.
    return gaps.gaps(a)


def reception(job,d,w,y):
    with np.load(target(job),allow_pickle=False) as r:
        wifi,ble=r['WIFI'][:,0],r['BLE4'][:,0]
    i,q=pm.clock(d,y)
    masks=dict(parsed_both=mask(d['t'],np.r_[wifi,ble]),parsed_wifi=mask(d['t'],wifi),
               retained_wifi=gaps.gaps(w['fix']))
    stats={}
    for key,absence in masks.items():
        stats[key]=Counter(ticks=int(absence.sum()),markers=int(absence[i].sum()))
    return stats


def signature():
    return dict(audit=hashfile(HERE/'audit.py'),prior=score.signature(),
                control=hashfile(HERE.parent/'track_pool'/'metrics.json'))


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    sig=manifest()
    controls=ctl.load_control()
    files=score.predictions()
    rows={m:[] for m in MODES}
    log=dict(source=signature(),reception={},modes={})
    people=[]
    for j,job in enumerate(pm.jobs()):
        d=get(job,sig)
        views={}
        for m in MODES:
            w=verified(ctl.path(job,m),controls)
            p=verified(score.file(job,m,False),files)
            views[m]=dict(baseline=w['screen'],single=follow.render(w,p,'single')[0])
            if m=='full':
                orig=w
        with np.load(pm.source(job),allow_pickle=False) as f:
            y=f['POSI']
        for m,v in views.items():
            rows[m].append(ctl.score_walk(job,d,v))
        people.append(details(job,d,orig,y))
        for k,v in reception(job,d,orig,y).items():
            log['reception'].setdefault(k,Counter()).update(v)
    for mode in MODES:
        summary=aggregate(rows[mode],people)
        log['modes'][mode]=summary
        print(mode,summary['single']['places'],summary['single']['routes'],flush=True)
    print(log['reception'],log['modes']['fast']['single'],flush=True)
    save('audit',log)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
