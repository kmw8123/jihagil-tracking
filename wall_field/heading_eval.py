"""Isolate displacement lost by missing-heading logic, including an all-walk stress test."""
from collections import Counter
import json
import numpy as np
from threadpoolctl import threadpool_limits
from turn_arrival.evaluate import measure
from . import control as c,atlas,train,bearing,radio,score


def outage_counts(r,v):
    absent=r['absent']
    mask=(r['active']==0)&(abs(r['arc'])>1.e-6)&absent
    if not mask.any():
        return Counter()
    return Counter(affected_walks=1,ticks=len(mask),magnetic_gap=int(absent.sum()),
        interrupted=int(mask.sum()),missing_steps_m=float(abs(r['arc'][mask]).sum()),
        step_sum_m=float(abs(r['arc']).sum()),active_sum_m=float(abs(r['active']).sum()),
        relative_nonzero=int((mask&(abs(v)>.01)).sum()))


def variants(s,r,layers):
    f=s[:,2]
    candidates=bearing.infer(f,r['arc'],r['pts'],r['p'],layers)
    initial=complex(*s[0,:2])
    forced={}
    original={}
    for name,branch in candidates.items():
        key='baseline' if name=='hold' else name
        forced[key]=bearing.show(initial,f,branch)
        original[key]=s if key=='baseline' else bearing.natural(s,r['absent'],branch,candidates['hold'])
    return forced,original,candidates['floorplan'][2]


def run():
    ctrl,maps=train.check()
    obs=c.load('radio')
    if obs['source']!=radio.signature() or len(obs['files'])!=63:
        raise ValueError('Changed radio model')
    src=dict(heading=c.hashfile(c.HERE/'heading_eval.py'),bearing=c.hashfile(c.HERE/'bearing.py'),
             radio=radio.signature(),atlas=atlas.version(),source=c.source())
    keys=('forced','natural')
    rows={k:[] for k in keys}
    stats={k:{} for k in keys}
    changes={k:{} for k in keys}
    checks=0
    counts=Counter()
    year=None
    only={k:[] for k in keys}
    for job in c.pm.jobs():
        if job[0]!=year:
            year=job[0]
            layers=atlas.load(year,4,maps)
        w=c.inputs(job,ctrl['files'])
        s=w['fast']
        r=c.verified(radio.path(job),obs['files'])
        np.testing.assert_array_equal(r['active'],w['v'][c.MODES.index('fast')])
        forced,original,v=variants(s,r,layers)
        counts.update(outage_counts(r,v))
        j=len(s)//2
        small={k:a if k=='pts' else a[:j] for k,a in r.items()}
        a,b,q=variants(s[:j],small,layers)
        for x,y in ((forced,a),(original,b)):
            for name in x:
                np.testing.assert_allclose(x[name][:j],y[name],atol=1.e-7,rtol=0.)
        np.testing.assert_allclose(v[:j],q,atol=1.e-7,rtol=0.)
        checks+=1
        for key,views in zip(keys,(forced,original),strict=True):
            measure(dict(screen=views['baseline'],active=r['arc']),views,stats[key],changes[key])
            entry=c.ctl.score_walk(job,w,views)
            rows[key].append(entry)
            if r['absent'].any():
                only[key].append(entry)
    for key in ('missing_steps_m','step_sum_m','active_sum_m'):
        counts[key]=round(counts[key],4)
    out=dict(source=src,counts=counts,checks=checks)
    ref=score.prior()['fast']['scores']['propagated']
    for key in keys:
        z=c.ctl.summary(rows[key])
        affected=c.ctl.summary(only[key])
        if key=='natural':
            for k in ref:
                if k!='vs_baseline' and z['baseline'][k]!=ref[k]:
                    raise ValueError('Different original display')
        for k,t in z.items():
            if t['floor_count']!=ref['floor_count'] or t['references']!=691 or t['missing']:
                raise ValueError('Changed floors or observations')
            m=stats[key][k]
            m['ratio']=round(m.pop('distance')/m.pop('imu'),6)
            print(key,k,t['pass3'],t['pass5'],affected[k]['pass5'],m['reverse'],flush=True)
        out[key]=dict(scores=z,affected=affected,motion=stats[key])
    if checks!=63 or len(only['natural'])!=obs['walks']:
        raise ValueError('Incomplete stress test')
    print(counts)
    (c.HERE/'heading.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n','utf8',newline='\n')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
