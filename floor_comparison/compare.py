"""Compare two frozen displays at identical validation marks. No training or raw test access."""
from collections import Counter, defaultdict
import json
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
COUNTS = {'2018': 15, '2019': 9, '2020': 13, '2022': 24, '2025': 2}
LEVELS = ('ok', 'xy', 'floor', 'both')  # wrong XY only, wrong floor only, both wrong
KEYS = ('n', 'hit5', 'hit3', 'xy_only', 'floor_only', 'both', 'floor_ok', 'xy_ok')
REPORT_KEYS = ('references', 'pass5', 'pass3', 'wrong_xy_only', 'wrong_floor_only',
               'wrong_both', 'floor_count', 'xy_count')


def read(rel):
    return json.loads((ROOT / rel).read_text('utf8'))


def historical():
    """Use repository aggregates only, including the previously published 422-mark replay."""
    single = read('compass/test.json')
    ages = read('paired/audit.json')['test']['ages']
    multi = read('paired/test_baseline.json')
    one = {key: {k: single[key][single['selected']][k] for k in ('n', 'within5', 'no_fix')}
           for key in ('all', '0_10', '10_30', '30_60', '60_plus')}
    one['paths'] = single['all'][single['selected']]['paths']
    old = {k: dict(zip(KEYS, [z[i] for i in REPORT_KEYS])) for k, z in multi.items()}
    n = old['all']['n']
    a = one['all']['within5'] / one['all']['n']
    b = sum(one[k]['within5'] / one[k]['n'] * ages[group]['references']
            for k, group in zip(('0_10', '10_30', '30_60', '60_plus'), 'abcd')) / n
    c, d = old['all']['xy_ok'] / n, old['all']['hit5'] / n
    if (sum(x['references'] for x in ages.values()) != n or
            sum(x['pass5'] for x in ages.values()) != old['all']['hit5']):
        raise ValueError('Invalid aggregate totals')
    return dict(single=one, multi=old, ages=ages,
                descriptive_pct=[round(100 * x, 4) for x in (a, b, c, d)],
                gap_pp=[round(100 * x, 4) for x in (a-b, b-c, c-d)])


def load(dev, year, j):
    if year not in COUNTS or not isinstance(j, int) or not 0 <= j < COUNTS[year]:
        raise ValueError('Only enumerated validation walks')
    if dev.resolve().is_relative_to(ROOT):
        raise ValueError('External cache required')
    name = f'validation-{j:03}'
    split = dev / 'heldout_sources' if year == '2018' else dev
    with np.load(split / year / 'validation' / (name + '.npz'), allow_pickle=False) as f:
        y = f['POSI']
    with np.load(dev / 'corridor_bank01' / year / (name + '-in.npz'), allow_pickle=False) as f:
        t, origin, pressure = f['t'], f['origin'], bool(f['pressure'].item())
        np.testing.assert_array_equal(f['start'], y[0])
        ref = f['ref'].item()
        expected = (y[0, [2, 1]] - origin[::-1])*[111320*np.cos(np.deg2rad(origin[0])), 111320]
        np.testing.assert_allclose(ref, complex(*expected), rtol=0., atol=1.e-6)
    with np.load(dev / 'signal_path01' / year / (name + '-best.npz'), allow_pickle=False) as f:
        paths = {'now': f['view']}
    if year != '2018':
        base = dev / 'pairs02' / year
        np.testing.assert_array_equal(np.load(base / (name + '-labels.npy'), allow_pickle=False), y)
        with np.load(base / (name + '.npz'), allow_pickle=False) as f:
            np.testing.assert_array_equal(f['t'], t)
            np.testing.assert_array_equal(f['start'], y[0])
            np.testing.assert_allclose(f['ref'], ref, rtol=0., atol=1.e-6)
            if bool(np.isfinite(f['obs_p'][0])) != pressure:
                raise ValueError('Pressure availability mismatch')
            paths['old'] = f['base']
    return y, t, origin, pressure, paths


def inspect(y, t, origin, pressure, paths, year):
    if (not np.isfinite(y[:, :4]).all() or not np.all(np.diff(y[:, 0]) > 0) or
            not np.isfinite(origin).all() or not np.isfinite(t).all() or
            not np.all(y[:, 3] == np.rint(y[:, 3])) or not np.allclose(np.diff(t), .5)):
        raise ValueError('Unexpected labels or clock')
    stamps = y[1:, 0]
    ix = np.searchsorted(t, stamps, side='right') - 1
    if (ix < 0).any() or (stamps - t[ix] > .501).any():
        raise ValueError('Clock mismatch')
    xy = (y[1:, [2, 1]] - origin[::-1]) * [111320 * np.cos(np.deg2rad(origin[0])), 111320]
    delta = np.diff(y[:, 3])
    changed = delta != 0
    last = np.maximum.accumulate(np.where(changed, stamps, -np.inf))
    after = np.isfinite(last) & ~changed
    following = np.r_[False, changed[:-1]] & after
    rows = dict(delta=delta, age=stamps-last, elapsed=stamps-y[0, 0], following=following,
                pressure=np.full(len(ix), pressure), year=np.full(len(ix), year),
                prev_changed=np.r_[False, changed[:-1]], end=np.arange(len(ix)) == len(ix)-1)
    for key, view in paths.items():
        if view.shape != (len(t), 3) or not np.isfinite(view[ix]).all():
            raise ValueError('Missing estimate cannot be discarded')
        level = view[ix, 2]
        dist = np.linalg.norm(view[ix, :2] - xy, axis=1)
        state = (dist > 5.).astype(int) + 2*(level != y[1:, 3])
        rows[key] = state
        rows[key+'_dist'] = dist
        rows[key+'_delta'] = np.diff(np.r_[y[0, 3], level])
        rows[key+'_prev'] = np.r_[0, state[:-1]]  # supplied start
        rows[key+'_next'] = np.r_[state[1:], -1]
        # Descriptive screen timing only, never substituted into on-time scoring.
        delay = np.full(len(state), np.inf)
        for j in np.flatnonzero(following):
            a, b = ix[j-1] + 1, ix[j] + 1
            good = view[a:b, 2] == y[j, 3]
            if len(good) >= 5:  # five ticks span 2 s
                hits = np.flatnonzero(np.convolve(good.astype(int), np.ones(5), 'valid') == 5)
                if len(hits):
                    delay[j-1] = t[a + hits[0] + 4] - stamps[j-1]
        rows[key+'_delay'] = delay
    rows['until_next'] = np.r_[np.diff(stamps), 0.]
    return rows


def masks(d):
    delta = d['delta']
    change = delta != 0
    one, many = abs(delta) == 1, abs(delta) >= 2
    later = (d['age'] > 0) & np.isfinite(d['age'])
    ret = dict(all=np.ones(len(delta), bool), same=~change, change=change,
               single=one, multi=many, up=delta > 0, down=delta < 0,
               before_first=~np.isfinite(d['age']), after_first=later, next_same=d['following'],
               onward=later & ~d['following'], consecutive=change & d['prev_changed'],
               post_30=later & (d['age'] <= 30), post_late=later & (d['age'] > 30),
               first60=d['elapsed'] <= 60, later=d['elapsed'] > 60,
               long_no_change=(d['elapsed'] > 60) & ~np.isfinite(d['age']),
               long_after_change=(d['elapsed'] > 60) & later)
    for status, tag in ((True, 'pressure'), (False, 'no_pressure')):
        has = d['pressure'] == status
        ret[tag] = has
        for k in ('change', 'single', 'multi', 'same'):
            ret[tag+'_'+k] = has & ret[k]
        for k in ('all', 'change', 'single', 'multi', 'same', 'next_same', 'onward'):
            ret['matched_'+tag+'_'+k] = (d['year'] == '2022') & has & ret[k]
    for yr in np.unique(d['year']):
        ret[str(yr)] = d['year'] == yr
    return ret


def count(x):
    return int(np.sum(x))


def stats(d, key, mask):
    state = d[key][mask]
    floor = state >= 2
    xy = state % 2 == 1
    dist = d[key+'_dist'][mask]
    prior = d[key+'_prev'][mask]
    return dict(n=len(state), hit5=count(state == 0), hit3=count((dist <= 3) & ~floor),
                xy_only=count(state == 1), floor_only=count(state == 2), both=count(state == 3),
                floor_ok=count(~floor), xy_ok=count(~xy),
                xy_continuing=count(xy & (prior % 2 == 1)),
                floor_continuing=count(floor & (prior >= 2)),
                median_xy_m=round(float(np.median(dist)), 3) if len(dist) else None)


def transitions(d, key, mask):
    use = mask & (d['delta'] != 0)
    true, pred = d['delta'][use], d[key+'_delta'][use]
    state = d[key][use]
    exact, bad = true == pred, state >= 2
    prev = d[key+'_prev'][use]
    following = d[key+'_next'][use]
    next_same = np.zeros_like(use)
    # following is false on the first mark of each walk, and end excludes the last mark.
    next_same[:-1] = d['following'][1:]
    same = next_same[use] & ~d['end'][use]
    wait = d[key+'_delay'][use]
    budget = d['until_next'][use]
    def timing(limit):
        m = same & bad & (budget >= limit)
        return dict(eligible=count(m), displayed_2s=count(m & (wait <= limit)))
    return dict(n=len(true), exact=count(exact), unchanged=count(pred == 0),
                opposite=count(pred * true < 0), magnitude_error=count((pred * true > 0) & ~exact),
                right_direction_wrong_floor=count(bad & (pred * true > 0)),
                exact_wrong_floor=count(exact & bad), fixed_despite_wrong_delta=count(~exact & ~bad),
                bad_floor=count(bad), from_known=count(prev < 2), failed_from_known=count((prev < 2) & bad),
                next_same_available=count(same & bad),
                floor_recovered=count(same & bad & (following < 2)),
                joint_recovered=count(same & bad & (following == 0)),
                display_5s=timing(5), display_10s=timing(10), display_20s=timing(20),
                previous_xy_miss=count(prev % 2 == 1))


def combined(rows, keys):
    d = {k: np.concatenate([s[k] for s in rows]) for k in rows[0] if all(k in r for r in rows)}
    out = dict(records=len(rows), groups={}, changes={})
    for k, m in masks(d).items():
        z = {a: stats(d, a, m) for a in keys}
        if len(keys) == 2:
            a, b = d['old'][m], d['now'][m]
            z['old_to_now'] = np.bincount(4*a+b, minlength=16).reshape(4, 4).tolist()
            z['gained'] = count((a > 0) & (b == 0))
            z['lost'] = count((a == 0) & (b > 0))
        out['groups'][k] = z
        if k in ('change', 'single', 'multi', 'pressure', 'no_pressure',
                 'matched_pressure_all', 'matched_no_pressure_all'):
            out['changes'][k] = {a: transitions(d, a, m) for a in keys}
    return out

def compare(dev):
    records = []
    matches = defaultdict(Counter)
    for year, n in COUNTS.items():
        for j in range(n):
            y, t, origin, pressure, paths = load(dev, year, j)
            if year == '2022':
                matches[pressure][tuple(map(tuple, y[:, 1:4]))] += 1
            records.append(inspect(y, t, origin, pressure, paths, year))
    if not matches[False] or matches[False] != matches[True]:
        raise ValueError('2022 routes or repetition weights do not match')
    report = dict(archived=historical(), matrix_order=LEVELS,
                  directed_2022_routes=len(matches[True]), records_per_pressure_group=sum(matches[True].values()),
                  common=combined([r for r in records if 'old' in r], ('old', 'now')),
                  current=combined(records, ('now',)))
    baseline = read('paired/validation_baseline.json')
    replay = read('signal_path/replay.json')['scores']
    for k, v in baseline.items():
        row = report['common']['groups'][k.replace('stable', 'same')]['old']
        verify(row, v)
    for kind, group in (('common', 'previous'), ('current', 'all')):
        verify(report[kind]['groups']['all']['now'], replay[group]['live'])
    for year in COUNTS:
        verify(report['current']['groups'][year]['now'], replay[year]['live'])
    return report


def verify(row, expected):
    for k, s in zip(KEYS, REPORT_KEYS):
        if row[k] != expected[s]:
            raise ValueError(f'Inconsistent validation total {k}, {row[k]} vs {expected[s]}')


if __name__ == '__main__':
    data = compare(Path(os.environ['JIHAGIL_DATA']))
    path = HERE / 'report.json'
    raw = json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    if path.exists() and json.loads(raw) != json.loads(path.read_text('utf8')):
        raise RuntimeError('Published totals differ')
    if not path.exists():
        path.write_text(raw, encoding='utf8', newline='\n')
    for key in ('all', 'single', 'multi', 'next_same', 'onward'):
        print(key, data['common']['groups'][key])
