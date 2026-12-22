"""One frozen, paired development comparison. No recording data are persisted."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np

from signal_match.extract import target
from signal_match.train import source
from slot_signal.orbit_eval import (step, jobs, file, load, inputs, alternatives, isolated,
                                    tracks, score, package, paired, verify, checksum, ROOT)
from .delay import adjustment


HERE = Path(__file__).resolve().parent


def replay(job):
    if job not in jobs():
        raise ValueError('Development validation only')
    d, q = step(job)
    pts, p, fallback, absent = inputs(job, d)
    loc = isolated(q, pts, p)
    z, ok, v = alternatives(q['prior'], q['v'], pts, fallback)['turn']
    take = ok & absent
    joint = dict(q, v=np.where(take, v, q['v']))
    baseline = np.where(take, z, loc)
    t, pos = q['t'], q['prior']
    with np.load(file(job, 'prediction'), allow_pickle=False) as f:
        active = f['ready']
    with np.load(file(job), allow_pickle=False) as f:
        seen = f['time'][f['kind'] == 0]
    with np.load(target(job), allow_pickle=False) as f:
        w, m = f['WIFI'][:, :2], f['MAGN'][:, :2]
    use = active & ~take & (abs(loc - (pos[:, 0]+1j*pos[:, 1])) > 1.e-8)
    delta, recent, lag, status = adjustment(t, q['v'], pos[:, 2], d['start'][3], use, w, m, seen)
    prefix = 0
    if job[2] == 0:
        for n in [len(t)//3, 2*len(t)//3]:
            last = t[n-1]
            change, cur, *_ = adjustment(t[:n], q['v'][:n], pos[:n, 2], d['start'][3], use[:n],
                                         w[w[:, 0] <= last], m[m[:, 0] <= last], seen[seen <= last])
            np.testing.assert_allclose(change, delta[:n], rtol=0., atol=1.e-8)
            np.testing.assert_allclose(cur, recent[:n], rtol=0., atol=1.e-8)
            prefix += n
    paths = tracks(joint, dict(prior=baseline, adjusted=baseline+delta))
    np.testing.assert_allclose(paths['prior'], load(file(job, 'shift'))['turn'], atol=1.e-6, rtol=0.)
    np.testing.assert_array_equal(paths['prior'][:, 2], paths['adjusted'][:, 2])
    if not np.any(delta):
        np.testing.assert_array_equal(paths['prior'], paths['adjusted'])
    # Take reference times only after both trajectories are fixed.
    with np.load(source(job), allow_pickle=False) as f:
        j = t.searchsorted(f['POSI'][1:, 0], side='right')-1
    dist = np.linalg.norm(paths['adjusted'][:, :2]-paths['prior'][:, :2], axis=1)
    details = np.c_[recent[j], abs(delta[j]), dist[j]]
    timing = dict(ticks=len(t), direct=int((abs(delta) > 1.e-6).sum()), prefix_ticks=prefix,
                  display=int((dist > 1.e-6).sum()))
    return score(job, d, paths), details, lag, status, timing


def pctl(x, p=50):
    valid = x[np.isfinite(x)]
    return round(float(np.percentile(valid, p)), 4) if len(valid) else None


def breakdown(rows):
    prior, after = (np.vstack([r[0][0][2][key] for r in rows]) for key in ('prior', 'adjusted'))
    delay, raw, shown = np.vstack([r[1] for r in rows]).T
    lag, status = (np.concatenate([r[k] for r in rows]) for k in (2, 3))
    clock = dict(batches=len(lag), median_s=pctl(lag), p90_s=pctl(lag, 90))
    clock.update({key:int((status == key).sum()) for key in ('clock', 'invalid', 'few', 'short', 'delay')})
    timeline = {k:sum(r[4][k] for r in rows) for k in rows[0][4]}
    timeline.update(records=len(rows), records_changed=sum(r[4]['direct'] > 0 for r in rows))
    x, y = prior[:, 0], after[:, 0]
    same = prior[:, 1] == 1
    hit = same & (x <= 5.)
    better = same & (y <= 5.)
    def stat(mask):
        n = lambda a: int((mask & a).sum())
        return dict(n=int(mask.sum()), prior=n(hit), adjusted=n(better), gained=n(~hit & better),
                    lost=n(hit & ~better), delay_known=n(np.isfinite(delay)), delayed=n(delay >= .5),
                    direct=n(raw > 1.e-6), output_changed=n(shown > 1.e-6),
                    median_lag_s=pctl(delay[mask]), median_before_m=pctl(x[mask]),
                    median_after_m=pctl(y[mask]), closer=n(y < x-1.e-6), farther=n(y > x+1.e-6),
                    over7_after=n(y > 7.), new_5_to_7=n(hit & (y > 5.) & (y <= 7.)))
    return dict(clock=clock, timeline=timeline, all=stat(np.ones(len(hit), dtype=bool)),
                joint=stat(hit), five_to_seven=stat(same & (x > 5.) & (x <= 7.)),
                seven_to_fifteen=stat(same & (x > 7.) & (x <= 15.)), far=stat(same & (x > 15.)),
                floor_miss=stat(~same), no_clock_or_stale=stat(~np.isfinite(delay)),
                recent_short=stat(delay < .5), recent_delayed=stat(delay >= .5))


def summarize(rows):
    r = package([row[0] for row in rows])
    r['routes'] = paired([row[0] for row in rows])
    r['timing'] = {}
    expected = json.loads((ROOT/'slot_signal/realtime.json').read_text('utf8'))
    for year, group in r['scores'].items():
        for key in ('pass5','pass3','floor_count','changes_joint','wrong_xy_only','p90_m'):
            if group['prior'][key] != expected['scores'][year]['live'][key]:
                raise ValueError((year, key))
        subset = [r for r in rows if year in ('all',r[0][0][0]) or
                  (year == 'previous' and r[0][0][0] != '2018')]
        r['timing'][year] = breakdown(subset)
    return r


def signature():
    files = ['scan_lag/PLAN.md','scan_lag/delay.py','scan_lag/validate.py',
             'slot_signal/realtime.json','slot_signal/orbit_eval.py','slot_signal/validate.py',
             'slot_signal/features.py','slot_signal/orbit.py','signal_match/features.py',
             'causal_audit/isolated.py','walking_signal/local.py','walking_signal/screen.py']
    return {name:checksum(ROOT/name) for name in files}


if __name__ == '__main__':
    verify(HERE/'lock.json', signature())
    with ProcessPoolExecutor(max_workers=2) as pool:
        result = summarize(list(pool.map(replay, jobs())))
    print(result['scores']['all'])
    print(result['timing']['all'])
    verify(HERE/'validation.json', result)
