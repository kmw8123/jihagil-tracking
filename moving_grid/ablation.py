"""Keep original arrival times for exactly one receiver using the frozen schedule model."""
import sys
from collections import Counter, defaultdict

import numpy as np
from threadpoolctl import threadpool_limits

from . import HERE, SITES, check, read, save, source
from . import schedules as s

KINDS = {'wifi': 0, 'ble': 1}
g, ev = s.g, s.ev


def version():
    return s.version() | source('ablation.py ABLATION.md schedule-off.json '
                                'schedule-sparse.json schedule-full.json')


def select(w, keys, case):
    """Dropping the other channel must commute with the original eligibility filter."""
    if case not in KINDS:
        raise ValueError('Unknown single receiver')
    kind = KINDS[case]
    packet = g.learn.h.PACKET
    keep = w['kind'] == kind
    only = {k: w[k] for k in ('t', 'mag', 'valid')}
    only.update({k: w[k][keep] for k in packet})
    full = s.r.select(w, keys, 'full')
    allowed = full['kind'] == kind
    observed = s.r.select(only, keys, 'full')
    for name in packet:
        np.testing.assert_array_equal(observed[name], full[name][allowed])
    check((observed['kind'] == kind).all() and
          np.isin(observed['source'], keys[kind]).all() and
          (observed['age'] <= 5.).all() and (observed['db'] > -104.).all(),
          'Receiver mask or eligibility violation')
    return only, observed


def one(case, w, grid, a, atlas, keys):
    only, observed = select(w, keys, case)
    out, fresh = s.one('full', only, grid, a, atlas, keys)
    events = np.unique(observed['time'])
    t = a['t']
    check((events > t[0]-.5).all() and (events <= t[-1]).all(), 'Arrival outside walk')
    expected = np.zeros(len(t), bool)
    expected[t.searchsorted(events)] = True
    np.testing.assert_array_equal(fresh, expected)
    np.testing.assert_array_equal(a['base'], out['prior'])
    return out, Counter(walks=1, ticks=len(t), ticks_with_reception=int(fresh.sum()),
                        wifi=int((observed['kind'] == 0).sum()),
                        ble=int((observed['kind'] == 1).sum()), times=len(events))


def main(case):
    check(case in KINDS, 'Expected wifi or ble')
    name = 'ablation-' + case
    check(not (HERE / (name+'.json')).exists(), 'Existing ablation result')
    src = version()
    refs = {label: read('schedule-'+label) for label in s.r.MODES}
    prior = read('results-phone')['values']['prior']
    for label, ref in refs.items():
        check(ref['source'] == s.version() and ref['schedule'] == label and
              ref['routes'] == 25 and ref['values']['prior'] == prior,
              'Changed schedule or baseline')
    prepared = g.p.ready()
    files = s.e.cache.ready('phone')
    samples = Counter()
    records, masks, stats = defaultdict(list), defaultdict(list), defaultdict(Counter)
    groups, routes = {}, []
    for site in SITES:
        net = s.r.load(site)
        atlas = s.Atlas(net)
        grid, keys = g.survey(g.p.train(site, prepared), net, 'research')
        for i in range(g.c.infer.rec.N[site]):
            frozen = s.e.cache.load(site, i, 'phone', files)
            a = {k: frozen[k] for k in ('t', 'v', 'base')}
            w = g.p.load((site, 'validation', i), prepared)
            check(not {'z', 'mark', 'POSI'} & set(w), 'Unexpected validation labels')
            out, counts = one(case, g.inputs(w, 'research'), grid, a, atlas, keys)
            samples.update(counts)
            for k in ('prior', 'support', 'recovery'):
                stats[k].update(ev.motion(a['base'], out[k]))
            # No scoring labels enter the prediction or the prefix checks.
            y = ev.truth(site, i)
            for k, v in out.items():
                records[k].append(ev.evaluate(a['t'], v, y, frozen['origin']))
            change = np.diff(y[:, 3]) != 0
            for k, flag in [('single', not change.any()), ('multi', change.any()),
                            ('hand_protocol', site in ('2018', '2019')),
                            *[(k, site == k) for k in SITES]]:
                masks[k].append(np.full(len(change), flag))
            masks['change'].append(change)
            masks['negative'].append(y[1:, 3] < 0)
            order = ev.points(y)
            routes.extend([groups.setdefault((site, min(order, order[::-1])), len(groups))]*len(change))
        print(case, site, samples['walks'], samples['ticks_with_reception'], flush=True)
    scores = s.e.compare(records, masks, routes)
    full = refs['full']['samples']
    check(scores['prior'] == prior and stats['prior'] == refs['full']['stats']['prior'],
          'Different control')
    check(samples[case] == full[case] and samples['wifi']+samples['ble'] == full[case] and
          0 < samples['ticks_with_reception'] <= samples['times'] <= full['times'] and
          samples['ticks_with_reception'] <= full['ticks_with_reception'],
          'Receiver coverage')
    check((len(routes), len(groups), samples['walks'], samples['ticks']) == (691, 25, 63, 56533)
          and src == version() and prepared == g.p.ready() and files == s.e.cache.ready('phone'),
          'Changed inputs or coverage')
    for k, v in scores.items():
        print(case, k, v['scores']['pass3'], v['scores']['pass5'], v['paired']['5'], flush=True)
    save(name, dict(source=src, schedule=case, values=scores, stats=stats,
                    samples=samples, routes=len(groups)))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
