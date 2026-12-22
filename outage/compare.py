"""Paired evaluation of a conservative display update, post-trial only."""
import sys
from collections import Counter
import numpy as np
from uah_trial import compare, landings, sensitivity
from history_rank.smooth import render as smooth
from . import cache, coast, replay, course, training, rotations, evaluate
from .cache import sv, HERE


def forecast(group):
    rows = replay.load(group)
    results = []
    for i,row in rows.items():
        a,imu,obs = cache.load(i)
        t = row['t']
        coef,base = training.parameters(None if i in cache.REG else i[0])
        raw = dict(imu,v=imu['v']/base)
        new = course.predict(raw,rotations.load(i,t),coef)
        rise = landings.activity(a['pressure'],float(a['height']))
        velocity = (.7*new['v']+.3*imu['v'])*(1.-.58*rise)
        moves = {}
        for mode,events in [('full',obs),('sparse',sensitivity.limited(t,obs,30.)),('none',{})]:
            baseline,recover = row[mode+'_baseline'],row[mode+'_recover']
            np.testing.assert_array_equal(sensitivity.age(t,events),row[mode+'_age'])
            damped = smooth(recover,velocity)
            full = coast.render(baseline,recover,velocity,events)
            cut = len(full)//2
            early = coast.render(baseline[:cut],recover[:cut],velocity[:cut],
                                  {k:v for k,v in events.items() if k<cut})
            np.testing.assert_array_equal(full[:cut],early)
            for view in (damped,full):
                np.testing.assert_array_equal(np.isfinite(view),np.isfinite(baseline))
                np.testing.assert_array_equal(baseline[:,2],view[:,2])
            moves[mode] = dict(damped=damped,coast=full)
        results.append(moves)
    return results


def report(group):
    predictions = forecast(group)
    rows = list(evaluate.records(group))
    controls = sv.train.jsonfile(HERE/(group+'.json'))
    if controls['source']!=replay.source() or controls['scoring']!=sv.train.digest(HERE/'evaluate.py'):
        raise ValueError('Repeat controls')
    modes = {}
    for mode in replay.MODES:
        fields = {k:[] for k in ('baseline','damped','coast')}
        counts = {k:Counter() for k in fields}
        groups = []
        for record,pred in zip(rows,predictions,strict=True):
            r,p,row,y = record
            t = row['t']
            for name,view in dict(baseline=row[mode+'_baseline'],**pred[mode]).items():
                counts[name].update(compare.profile(view))
                fields[name].append(compare.evaluate(t,view,y,row['origin']))
            k = t.searchsorted(y[1:,0],side='right')-1
            elapsed = np.where(k<0,np.inf,row[mode+'_age'][k]+y[1:,0]-t[k])
            groups.append(np.c_[elapsed,np.diff(y[:,3])!=0,np.full(len(k),p),np.full(len(k),r)])
        age,h,p,r = np.vstack(groups).T
        sets = dict(all=age>=0,recent=age<=5.,between=(age>5.)&(age<=15.),stale=age>15.,changed=h==1)
        sets.update({'phone_'+str(int(k)):p==k for k in np.unique(p)})
        sets.update({'route_'+str(int(k)):r==k for k in np.unique(r)})
        fields = {k:np.vstack(v) for k,v in fields.items()}
        scores = {k:compare.tables(e) for k,e in fields.items()}
        if scores['baseline']!=controls['modes'][mode]['scores']['baseline']:
            raise ValueError('Reproduction mismatch')
        paired = {k:{s:evaluate.delta(fields['baseline'][m],fields[k][m]) for s,m in sets.items() if m.any()}
                  for k in ('damped','coast')}
        modes[mode] = dict(scores=scores,screens=counts,paired=paired)
        for name,stat in scores.items():
            print(group,mode,name,*(stat[m] for m in ['pass3','pass5','median_m','p90_m']),
                  counts[name]['reverse_1'],counts[name]['reverse_4'],flush=True)
    return dict(source={k:sv.train.digest(HERE/k) for k in ['coast.py','compare.py','../history_rank/smooth.py',
                group+'.json']},modes=modes)


if __name__=='__main__':
    for group in sys.argv[1:]:
        sv.train.dump(HERE/('display_'+group+'.json'),report(group))
