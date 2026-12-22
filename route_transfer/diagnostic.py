"""After scoring only. Compare stored grid candidates with measured markers.

Near/far refers to horizontal distance, even for the separate wrong-floor group.
At a marker use the latest half-second screen tick, then the last 1 Hz candidate
set (current), or all sets no more than 24 half-second ticks old (history).
Advance each coordinate with the intervening IMU displacement. No floor change
or missing screen may be crossed. Only positive scores are actionable. A second
count includes stored candidates whose scores were clipped to zero, excluding
zero padding. A completely zero record is indistinguishable from padding.

The maximum across the historical window breaks ties in favour of recent data.
Any-near and any-tick-near counts use the label to check existence only. They do
not account for display latency, route barriers or the cost of choosing badly.
"""
from collections import defaultdict
import numpy as np
from threadpoolctl import threadpool_limits
from tracking.train import xy
from . import evaluate as ev, coverage, infer, site17
from .train import HERE, code, dump, p


def version():
    return ev.version() | code('diagnostic.py')


def opportunities(w, y):
    s, v, t = w['s'], w['v'], w['t']
    z, score, strength = w['z'], w['score'], w['strength']
    n = len(t)
    if (not n or s.shape != (n, 3) or v.shape != (n,) or not np.isfinite(v).all()
            or not np.allclose(np.diff(t), .5, atol=1.e-6, rtol=0.)
            or z.ndim != 2 or len(z) != (n+1)//2 or not 1 <= z.shape[1] <= 8
            or score.shape != z.shape or strength.shape != z.shape):
        raise ValueError('Unaligned forecast')
    baseline = ev.evaluate(t, s, y, w['origin'])
    same = baseline[:, 1] == 1
    found = np.isfinite(baseline[:, 0])
    hit = ev.success(baseline)
    cohorts = dict(success=hit, xy_miss=same & ~hit,
                   wrong_floor=found & ~same, missing=~found)
    if not (np.stack(list(cohorts.values())).sum(0) == 1).all():
        raise ValueError('Overlapping outcomes')
    truth = xy(y[1:], w['origin'])
    target = truth[:, 0] + 1j*truth[:, 1]
    i = (t.searchsorted(y[1:, 0], side='right')-1).clip(0)
    start = ev.policy.before(np.where(np.isfinite(s).all(1), s[:, 2], np.nan))
    u = np.cumsum(v)
    # Latest first. An observation 12.5 s back on an odd tick must not enter.
    j = i[:, None]//2 - np.arange(13)
    valid = found[:, None] & (2*j >= start[i, None]) & (2*j >= i[:, None]-24)
    j = j.clip(0)
    q = score[j]
    valid = (valid[:, :, None] & np.isfinite(z[j]) & np.isfinite(q)
             & np.isfinite(strength[j]) & (q >= 0.) & (q <= 1.))
    stored = valid & ((q > 0.) | (strength[j] != 0.) | (z[j] != 0.))
    near = abs(z[j] + (u[i, None]-u[2*j])[:, :, None] - target[:, None, None]) <= 5.
    usable = valid & (q > 0.)
    rank = np.where(usable, q, -1.)
    winner = rank.argmax(2)
    first = np.take_along_axis(near, winner[:, :, None], axis=2)[:, :, 0]
    best = rank.max(2)
    result = {}
    for key, length in [('current', 1), ('history', 13)]:
        values = best[:, :length]
        r = np.arange(len(values))
        k = values.argmax(1)
        top = values[r, k]
        close = first[r, k]
        pos = usable[:, :length]
        qnear = near[:, :length]
        flags = dict(available=pos.any((1, 2)), any_near=(pos & qnear).any((1, 2)),
                     stored_near=(stored[:, :length] & qnear).any((1, 2)),
                     top_near=(top > 0.) & close, top_far=(top > 0.) & ~close)
        for threshold, tag in ((.60, '60'), (.80, '80')):
            flags['top'+tag+'_near'] = (top >= threshold) & close
            flags['top'+tag+'_far'] = (top >= threshold) & ~close
            if key == 'history':
                flags['any_tick'+tag+'_near'] = ((values >= threshold) & first).any(1)
                flags['any_tick'+tag+'_far'] = ((values >= threshold) & ~first).any(1)
        result[key] = flags
    return cohorts, result


def compare(mode, files, primary, external):
    outside = mode == 'external'
    groups, outcome = defaultdict(list), defaultdict(list)
    summary = dict(current=defaultdict(list), history=defaultdict(list))
    walks = 0
    for site in (site17.SITES if outside else p.YEARS):
        rows = site17.training(site, external) if outside else p.train(site, primary)
        idx = None
        count = len(site17.codes(site, 'validation')) if outside else infer.rec.N[site]
        for i in range(count):
            w = infer.get(site, i, mode, files)
            if idx is None:
                idx = coverage.Coverage(rows, w['origin'])
            y = ev.truth(site, i)
            cohorts, records = opportunities(w, y)
            walks += 1
            for key, mask in ev.labels(site, y, idx).items():
                groups[key].append(mask)
            for key, mask in cohorts.items():
                outcome[key].append(mask)
            for window, values in records.items():
                for key, mask in values.items():
                    summary[window][key].append(mask)
    outcome = {k:np.concatenate(x) for k,x in outcome.items()}
    data = {tag:{k:np.concatenate(x) for k,x in obs.items()} for tag,obs in summary.items()}
    grouped = {k:np.concatenate(x) for k,x in groups.items()}
    grouped['all'] = np.ones_like(outcome['success'])
    report = {}
    for tag, scope in grouped.items():
        report[tag] = {}
        for status, condition in outcome.items():
            m = scope & condition
            row = dict(n=int(m.sum()))
            for period, values in data.items():
                row[period] = {k:int(x[m].sum()) for k,x in values.items()}
            row['history_extra'] = int((m & data['history']['any_near'] &
                                        ~data['current']['any_near']).sum())
            report[tag][status] = row
    if len(grouped['all']) != (607 if outside else 691) or walks != (9 if outside else 63):
        raise ValueError('Incomplete assessment')
    return dict(walks=walks, groups=report)


def main():
    files = infer.frozen()
    src = version()
    primary, external = p.ready(), site17.ready()
    results = {}
    for mode in infer.MODES:
        results[mode] = compare(mode, files, primary, external)
        for name in ('all', 'disconnected'):
            for group, row in results[mode]['groups'][name].items():
                a, b = row['current'], row['history']
                print(mode, name, group, row['n'], a['any_near'], a['top60_near'],
                      a['top60_far'], a['top80_near'], a['top80_far'], b['any_near'],
                      b['top60_near'], b['top60_far'], flush=True)
    if files != infer.frozen() or src != version():
        raise ValueError('Changed forecast or source')
    dump(HERE/'diagnostic.json', dict(source=src, modes=results))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
