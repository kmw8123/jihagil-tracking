"""Paired counterfactual on already scored UAH traces. All post-launch marks."""
from collections import Counter
import sys
import numpy as np
from uah_trial import compare, release, score, development as dev
from . import replay
from .cache import sv,HERE


def records(group):
    rows = replay.load(group)
    if group=='development':
        meta = dev.ready()
        for pair,row in rows.items():
            yield *pair,row,dev.load(pair,meta)['reference']
        return
    frozen = score.forecasts()[0]
    with sv.data() as z:
        for i,row in rows.items():
            r,h,n = release.ASSIGNMENT[i]
            t,start,origin,views = frozen[i]
            for k,arr in [('t',t),('origin',origin),('start',start),('full_baseline',views['fused']),
                          ('none_baseline',views['map'])]:
                np.testing.assert_allclose(row[k],arr,atol=1e-7,rtol=0)
            with z.open(release.names(i)[1]) as stream:
                y = np.array([release.parse(line,origin) for line in stream if line.strip()])
            if len(y)!=n or not np.array_equal(y[0],start):
                raise ValueError('Checkpoint count or initial location changed')
            yield r,h,row,y


def delta(base,test):
    u,v = compare.success(base),compare.success(test)
    return dict(n=len(u),before=int(u.sum()),after=int(v.sum()),gain=int((v&~u).sum()),
                loss=int((u&~v).sum()))


def summarize(rows,mode):
    masks,methods = [],replay.POLICIES
    results = {k:[] for k in methods}
    profile = {k:Counter() for k in methods}
    for route,phone,row,y in rows:
        t = row['t']
        k = t.searchsorted(y[1:,0],side='right')-1
        age = np.where(k<0,np.inf,row[mode+'_age'][k]+y[1:,0]-t[k])
        masks.append(np.c_[age,np.diff(y[:,3])!=0,np.full(len(age),phone),np.full(len(age),route)])
        for policy in methods:
            view = row[mode+'_'+policy]
            profile[policy].update(compare.profile(view))
            results[policy].append(compare.evaluate(t,view,y,row['origin']))
    age,h,p,r = np.vstack(masks).T
    sets = dict(all=age>=0,recent=age<=5.,between=(age>5.)&(age<=15.),stale=age>15.,changed=h==1)
    sets.update({'phone_'+str(int(k)):p==k for k in np.unique(p)})
    sets.update({'route_'+str(int(k)):r==k for k in np.unique(r)})
    values = {k:np.vstack(v) for k,v in results.items()}
    for e in values.values():
        np.testing.assert_array_equal(e[:,1],values['baseline'][:,1])
    paired = {k:{s:delta(values['baseline'][m],values[k][m]) for s,m in sets.items() if m.any()}
              for k in methods[1:]}
    return dict(scores={k:compare.tables(v) for k,v in values.items()},screens=profile,paired=paired)


def report(group):
    rows = list(records(group))
    modes = {mode:summarize(rows,mode) for mode in replay.MODES}
    if group=='development':
        baseline = sv.train.jsonfile(sv.HERE/'validation.json')['scores']
        controls = dict(full=baseline['fused'],none=baseline['map'])
    else:
        baseline = sv.train.jsonfile(sv.HERE/'sensitivity.json')['scores']
        controls = {k:baseline[k] for k in replay.MODES}
    for mode,item in modes.items():
        if mode in controls and item['scores']['baseline']!=controls[mode]:
            raise ValueError('Control changed: '+mode)
        for k,stats in item['scores'].items():
            print(group,mode,k,*(stats[m] for m in ['pass3','pass5','floor_count','median_m','p90_m']),
                  item['screens'][k]['reverse_1'],item['screens'][k]['reverse_4'])
    return dict(source=replay.source(),scoring=sv.train.digest(HERE/'evaluate.py'),modes=modes)


if __name__=='__main__':
    group = sys.argv[1]
    sv.train.dump(HERE/(group+'.json'),report(group))
