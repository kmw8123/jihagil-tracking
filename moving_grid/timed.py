"""Fixed observation clock. Select Wi-Fi receipt times before transmitter eligibility."""
from collections import Counter, defaultdict

import numpy as np
from threadpoolctl import threadpool_limits

from . import HERE, SITES, check, read, save, source, ablation

s = ablation.s
g, ev = s.g, s.ev
PERIOD = 60  # half-second ticks
WINDOW = 5.


def version():
    return s.version() | source('timed.py TIMED.md ablation.py ../signal_match/extract.py '
                                'schedule-full.json schedule-off.json schedule-sparse.json')


def clock(t, arrivals):
    """Return one latest raw receipt and its delivery time per nonempty opportunity."""
    t, arrivals = np.asarray(t), np.asarray(arrivals)
    check(t.ndim == arrivals.ndim == 1 and len(t) > 0 and np.isfinite(t).all()
          and np.isfinite(arrivals).all() and (np.diff(arrivals) >= 0).all()
          and np.allclose(np.diff(t), .5, rtol=0., atol=1.e-6), 'Bad receipt or model clock')
    slots = t[::PERIOD]
    i = arrivals.searchsorted(slots, side='right') - 1
    ready = slots[i >= 0]
    stamp = arrivals[i[i >= 0]]
    good = (stamp > t[0]-.5) & (ready-stamp <= WINDOW)
    return stamp[good], ready[good]


def select(w, arrivals):
    """Keep even unusable latest receipt times. Do not fall back to an earlier batch."""
    source_time, delivery = clock(w['t'], arrivals)
    when = w['time']
    check(when.ndim == 1 and all(w[k].shape == when.shape for k in g.learn.h.PACKET)
          and np.isfinite(when).all() and (np.diff(when) >= 0).all(), 'Bad packet clock')
    take = (w['kind'] == 0) & np.isin(when, source_time)
    moved = {k: w[k] for k in ('t', 'mag', 'valid')}
    moved.update({k: w[k][take] for k in g.learn.h.PACKET})
    now = delivery[source_time.searchsorted(moved['time'])]
    wait = now - moved['time']
    check((wait >= 0.).all() and (wait <= WINDOW).all(), 'Bad observation delay')
    moved['age'] = moved['age'].astype(float) + wait
    moved['time'] = now
    slots = len(w['t'][::PERIOD])
    available = len(np.unique(now))
    counts = Counter(scheduled=slots, no_recent=slots-len(delivery),
                     no_registered_rows=len(delivery)-available, with_rows=available)
    return moved, counts


def one(w, arrivals, grid, a, atlas, keys):
    moved, counts = select(w, arrivals)
    # Verify timing selection itself in addition to schedules.one's post-selection prefix test.
    n = len(w['t'])//2
    prefix = g.c.infer.truncate(w, n)
    part, _ = select(prefix, arrivals[arrivals <= prefix['t'][-1]])
    expected = g.c.infer.truncate(moved, n)
    for key in part:
        np.testing.assert_array_equal(part[key], expected[key])
    out, samples = ablation.one('wifi', moved, grid, a, atlas, keys)
    counts['usable'] = samples['times']
    counts['all_filtered'] = counts.pop('with_rows')-counts['usable']
    check(samples['ble'] == 0 and samples['ticks_with_reception'] == counts['usable'],
          'Different delivery count')
    return out, samples, counts


def rates(counts):
    n = counts['scheduled']
    bins = [counts[k] for k in ('no_recent', 'no_registered_rows', 'all_filtered', 'usable')]
    check(n > 0 and min(bins) >= 0 and sum(bins) == n, 'Incomplete opportunities')
    return dict(counts, empty=n-counts['usable'], usable_pct=round(100.*counts['usable']/n, 4))


def main():
    check(not (HERE/'timed.json').exists(), 'Existing timed result')
    src = version()
    prior = read('results-phone')['values']['prior']
    refs = {key: read('schedule-'+key) for key in s.r.MODES}
    for key, ref in refs.items():
        check(ref['values']['prior'] == prior and ref['source'] == s.version()
              and ref['schedule'] == key, 'Schedule comparator changed')
    prepared = g.p.ready()
    files = s.e.cache.ready('phone')
    records, masks, stats = defaultdict(list), defaultdict(list), defaultdict(Counter)
    groups, routes = {}, []
    total, samples, by_site = Counter(), Counter(), {}
    for site in SITES:
        net = s.r.load(site)
        grid, keys = g.survey(g.p.train(site, prepared), net, 'research')
        atlas = s.Atlas(net)
        local = Counter()
        for i in range(g.c.infer.rec.N[site]):
            frozen = s.e.cache.load(site, i, 'phone', files)
            a = {k: frozen[k] for k in ('t', 'v', 'base')}
            job = site, 'validation', i
            w = g.p.load(job, prepared)
            check(not {'z', 'mark', 'POSI'} & set(w), 'Unexpected validation labels')
            # Slot caches omit unseen transmitters. Schedule from the anonymous time column.
            with np.load(g.p.aux.target(job), allow_pickle=False) as archive:
                arrivals = archive['WIFI'][:, 0].copy()
            out, counts, diagnostic = one(g.inputs(w, 'research'), arrivals, grid, a, atlas, keys)
            samples.update(counts)
            local.update(diagnostic)
            for k in ('prior', 'support', 'recovery'):
                stats[k].update(ev.motion(a['base'], out[k]))
            y = ev.truth(site, i)
            for k, v in out.items():
                records[k].append(ev.evaluate(a['t'], v, y, frozen['origin']))
            change = np.diff(y[:, 3]) != 0
            for k, flag in [('single', not change.any()), ('multi', change.any()),
                            ('hand_protocol', site in ('2018', '2019')),
                            *[(key, key == site) for key in SITES]]:
                masks[k].append(np.full(len(change), flag))
            masks['change'].append(change)
            masks['negative'].append(y[1:, 3] < 0)
            order = ev.points(y)
            routes.extend([groups.setdefault((site, min(order, order[::-1])), len(groups))]*len(change))
        by_site[site] = rates(local)
        total.update(local)
        print(site, samples['walks'], by_site[site], flush=True)
    scores = s.e.compare(records, masks, routes)
    check(scores['prior'] == prior and stats['prior'] == refs['full']['stats']['prior'],
          'Changed prior')
    check((len(routes), len(groups), samples['walks'], samples['ticks']) == (691, 25, 63, 56533)
          and 0 < total['usable'] == samples['times'] <= samples['wifi']
          and samples['wifi'] <= refs['full']['samples']['wifi'] and samples['ble'] == 0
          and src == version() and prepared == g.p.ready() and files == s.e.cache.ready('phone'),
          'Changed inputs or counts')
    diagnostics = dict(period_s=PERIOD*.5, max_delay_s=WINDOW, prefix_checks=samples['walks'],
                       total=rates(total), by_site=by_site)
    for k, v in scores.items():
        print(k, v['scores']['pass3'], v['scores']['pass5'], v['paired']['5'], flush=True)
    save('timed', dict(source=src, schedule='timed', values=scores, stats=stats, samples=samples,
                       routes=len(groups), diagnostics=diagnostics))


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
