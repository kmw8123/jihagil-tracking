"""Fixed pressure, displacement, GPS and floor. Score only after all forecasts."""
from collections import Counter, defaultdict
import json
import numpy as np
from threadpoolctl import threadpool_limits
from radio_budget import run as r
from segment_motion import prepare as prep
from pressure_pair import evaluate as ev
from vertical_stride.guard import apply_guard
from vertical_stride.stream import load_config
from . import CASES, SITES, HERE, read, check, version


def difference(v, delta, active, take):
    if (v.ndim != 1 or not len(v) or take.dtype.kind != 'b' or
            any(a.shape != v.shape or not np.isfinite(a).all() for a in (v, delta, active, take))):
        raise ValueError('Invalid displacement')
    check(np.array_equal(active[~take], delta[~take]), 'Unexplained heading change')
    a = abs(v - delta) > .001
    b = abs(delta - active) > .001
    changed = abs(v - active) > .001
    return Counter(ticks=len(v), walks=1, different=int(changed.sum()), take=int(take.sum()),
                   stride=int(a.sum()), heading=int(b.sum()),
                   stride_only=int((changed & a & ~b).sum()),
                   heading_only=int((changed & ~a & b).sum()),
                   both=int((changed & a & b).sum()),
                   accumulated=int((changed & ~a & ~b).sum()),
                   cancelled=int((~changed & (a | b)).sum()),
                   held_zero=int((b & (abs(active) <= 1.e-10)).sum()))


def mask(aux, raw, start, case):
    check(case in CASES, 'Unknown receiver combination')
    allowed = {'full': [0, 1], 'wifi': [0], 'ble': [1], 'none': []}[case]
    obs = r.withhold(aux, start, case)
    reg = r.restrict(raw, obs, case)
    sel = np.isin(raw['kind'], allowed)
    for key in raw:
        np.testing.assert_array_equal(reg[key], raw[key][sel])
    for kind, key in enumerate(('WIFI', 'BLE4')):
        np.testing.assert_array_equal(obs[key], aux[key] if kind in allowed else aux[key][:0])
    np.testing.assert_array_equal(obs['MAGN'], aux['MAGN'])
    return obs, reg


def fixed(d, plain, p):
    # Discard any heading selected by the radio stream and rebuild the entire
    # filtered path from the common position, floor and non-radio displacement.
    q = dict(d, prior=plain, p=p, active=d['delta'], take=np.zeros(len(d['v']), bool))
    q['z'] = r.isolated(dict(q, v=q['delta']), q['pts'], p)
    return q


def display(job, q):
    screen = r.display(q, r.models(job, q)['supported'])
    check(np.isfinite(screen).all(), 'Missing estimation')
    np.testing.assert_array_equal(screen[:, 2], q['prior'][:, 2])
    return screen


def forecast(job, index):
    site, part, i = job
    check(site in SITES and part == 'validation' and job in r.jobs(), 'Development only')
    old = r.signals(job)
    d = {k:old[k] for k in ('t', 'origin', 'ref', 'start', 'pts', 'pressure', 'v', 'delta')}
    snapshot = prep.load(site, i, index)
    for left, right in [('v', 'v'), ('active', 'rv'), ('t', 't'), ('origin', 'origin')]:
        np.testing.assert_array_equal(old[left], snapshot[right])
    inertia = r.inertial(job, d)
    delta = apply_guard(inertia, d['v'], *load_config())
    np.testing.assert_allclose(delta, d['delta'], rtol=0., atol=1.e-10)
    counts = difference(d['v'], d['delta'], old['active'], old['take'])
    plain = r.load(r.dest(job))['plain']
    np.testing.assert_array_equal(plain[:, :2], old['prior'][:, :2])
    with np.load(r.source(job), allow_pickle=False) as f:
        acc = f['ACCE']
    aux, reg = r.load(r.target(job)), r.load(r.file(job))
    weights = r.assets(site)
    paths = {}
    receptions = {}
    for mode in ('full', 'wifi', 'ble', 'none'):
        seen, kept = mask(aux, reg, d['start'][0], mode)
        # Only p passes into the comparison. r.stream computes it before
        # prior / heading fusion. Reproduce the reference too on full data.
        e, stat = r.stream(d, old['prior'] if mode == 'full' else plain, acc, seen,
                           kept, weights, inertia['turn'], site in r.YEARS)
        if mode == 'full':
            for k in ('p', 'z', 'take', 'active'):
                np.testing.assert_allclose(e[k], old[k], rtol=0., atol=1.e-6)
            paths['original'] = display(job, e)
            np.testing.assert_allclose(paths['original'], r.load(r.cache(job))['view'],
                                       atol=1.e-6, rtol=0.)
        receptions[mode] = Counter(dict(zip(('ticks', 'wifi_callbacks', 'ble_packets',
                                              'current_radio', 'registered'), map(int, stat[:5]))))
        q = fixed(d, plain, e['p'])
        paths[mode] = display(job, q)
        np.testing.assert_allclose(q['active'], delta, atol=1.e-10, rtol=0.)
        check(not q['take'].any(), 'Heading leaked')
    if not len(aux['BLE4']):
        for a, b in [('full', 'wifi'), ('ble', 'none')]:
            np.testing.assert_array_equal(paths[a], paths[b])
    record = site, i, d['t'], d['origin'], bool(d['pressure']), paths
    return record, counts, receptions


def summary(rows):
    by = {k: np.vstack([x['values'][k] for x in rows]) for k in ('original', *CASES)}
    ids = {}
    groups = []
    for x in rows:
        groups.extend([ids.setdefault(x['route'], len(ids))] * len(x['values']['full']))
    scores = {k: ev.stats(v) for k, v in by.items()}
    pairs = {}
    for left, right in [('none','wifi'), ('none','ble'), ('none','full'), ('wifi','full'), ('ble','full')]:
        np.testing.assert_array_equal(by[left][:, 1], by[right][:, 1])
        pairs[left + '_to_' + right] = ev.ev.paired(by[left], by[right], np.array(groups))
    return dict(walks=len(rows), routes=len(ids), scores=scores, paired=pairs)


def collect():
    src = version()
    check(r.lock() == read('../radio_budget/validation_lock'), 'Changed base model')
    index = prep.ready()
    jobs = list(r.jobs())
    check(len(set(jobs)) == len(jobs) == 63 and set(j[0] for j in jobs) == set(SITES),
          'Unexpected walk list')
    results = []
    motion = defaultdict(Counter)
    reception = defaultdict(Counter)
    for n, job in enumerate(jobs, 1):
        record, counts, rec = forecast(job, index)
        for k in ('all', job[0], 'pressure' if record[4] else 'absent'):
            motion[k].update(counts)
        for mode in CASES:
            reception[mode].update(rec[mode])
        results.append((record, rec['full']['ble_packets'] > 0))
        if n == 1 or n % 5 == 0:
            print('verified development forecasts', n, flush=True)
    check(src == version() and prep.ready() == index, 'Inputs changed')
    print('motion', motion['all'], flush=True)
    rows = defaultdict(list)
    for record, have_ble in results:
        x = ev.row(*record)
        for group in ('all', x['site'], 'ble_present' if have_ble else 'ble_absent',
                      'pressure' if x['pressure'] else 'absent'):
            rows[group].append(x)
    data = {key: summary(samples) for key, samples in rows.items()}
    ref = read('../radio_budget/validation')
    for key in ('all', *SITES):
        for mode, old in [('original', 'prior'), ('none', 'none')]:
            for item in ('pass5', 'pass3', 'floor_count', 'references', 'changes_joint'):
                check(data[key]['scores'][mode][item] == ref['scores'][key][old][item],
                      'Different baseline ' + key + '/' + mode + '/' + item)
    return dict(source=src, motion=motion, reception=reception, groups=data)


def main():
    with threadpool_limits(limits=1):
        report = collect()
    for label, score in report['groups']['all']['scores'].items():
        print(label, score['pass3'], score['pass5'], score['floor_count'], flush=True)
    dest = HERE / 'metrics.json'
    text = json.dumps(report, allow_nan=False, indent=2) + '\n'
    check(len(text.encode()) < 180000, 'Large report')
    if dest.exists():
        check(read('metrics') == report, 'Different stored report')
    else:
        with dest.open('x', encoding='utf8', newline='\n') as f:
            f.write(text)


if __name__ == '__main__':
    main()
