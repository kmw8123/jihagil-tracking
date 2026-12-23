"""Use observed marks only. The in-memory groups are never serialized."""
from collections import Counter, defaultdict
from statistics import median

import numpy as np

STATES = ('hit', 'xy', 'level')
PHASES = ('before', 'changed', 'following', 'between', 'other')
TIMES = ('up_to_10s', 'over_10_to_30s', 'over_30s')


def phases(change):
    """A change belongs to the later measured mark. The launch is never scored."""
    labels = []
    for k, now in enumerate(change):
        before = k+1 < len(change) and change[k+1]
        following = k > 0 and change[k-1]
        labels.append('changed' if now else 'between' if before and following
                      else 'before' if before else 'following' if following else 'other')
    return labels


def walk(site, number, points, t, scored):
    n = len(t)-1
    if (n < 1 or len(points) != n+1 or scored.shape != (n, 3) or not np.isfinite(scored).all()
            or not np.isfinite(t).all() or (np.diff(t) <= 0).any() or (scored[:, 0] < 0).any()
            or not np.isin(scored[:, 1:], (0, 1)).all()):
        raise ValueError('Invalid measured references')
    change = scored[:, 2].astype(bool)
    if not np.array_equal(change, np.diff([p[2] for p in points]) != 0):
        raise ValueError('Incorrect reference floor transition')
    sequence = tuple(points)
    reverse = sequence[::-1]
    orientation = 0 if sequence == reverse else 1 if sequence < reverse else -1
    route = (site, min(sequence, reverse))
    state = ['level' if not same else 'hit' if d <= 5 else 'xy' for d, same, _ in scored]
    rows = []
    for k, phase in enumerate(phases(change)):
        idx = k+1
        nxt = next((j for j in range(k+1, n) if state[j] == 'hit'), None)
        observed = None if nxt is None else float(t[nxt+1]-t[idx])
        rows.append(dict(site=site, walk=(site, number), route=route, multi=bool(change.any()),
                         place=(site, points[idx]), direction=orientation,
                         slot=(route, idx if orientation >= 0 else n-idx),
                         edge=(site, points[idx-1], points[idx]),
                         state=state[k], distance=float(scored[k, 0]), phase=phase,
                         previous=state[k-1] if k else 'start',
                         following=state[k+1] if k+1 < n else 'end',
                         next_hit=None if nxt is None else nxt-k, seconds=observed,
                         also_before=bool(change[k] and k+1 < n and change[k+1])))
    return rows


def frequencies(keys, items):
    counter = Counter(items)
    if set(counter)-set(keys):
        raise ValueError('Unknown group')
    return {k: counter[k] for k in keys}


def scores(rows):
    return dict(walks=len({r['walk'] for r in rows}), routes=len({r['route'] for r in rows}),
                n=len(rows), p3=sum(r['state'] == 'hit' and r['distance'] <= 3 for r in rows),
                **frequencies(STATES, (r['state'] for r in rows)))


def followup(rows):
    misses = [r for r in rows if r['state'] == 'xy']
    first = ('start', *STATES)
    last = (*STATES, 'end')
    cross = {k: frequencies(last, (r['following'] for r in misses if r['previous'] == k))
             for k in first}
    elapsed = [r['seconds'] for r in misses if r['seconds'] is not None]
    delay = frequencies(TIMES, (TIMES[0] if t <= 10 else TIMES[1] if t <= 30 else TIMES[2]
                                for t in elapsed))
    return dict(previous=frequencies(first, (r['previous'] for r in misses)),
                following=frequencies(last, (r['following'] for r in misses)),
                cross=cross,
                next_hit=frequencies(('one', 'two', 'later', 'not_observed'),
                                     ('not_observed' if r['next_hit'] is None
                                      else 'one' if r['next_hit'] == 1
                                      else 'two' if r['next_hit'] == 2 else 'later' for r in misses)),
                lag=delay, median_lag_s=round(float(median(elapsed)), 1) if len(elapsed) >= 5 else None,
                range_m=frequencies(('5_to_7', '7_to_15', 'above_15'),
                                    ('5_to_7' if r['distance'] <= 7 else '7_to_15'
                                     if r['distance'] <= 15 else 'above_15' for r in misses)))


def episodes(walks):
    runs = []
    for rows in walks:
        segment = []
        for row in rows:
            if row['state'] == 'hit':
                continue
            segment.append(row['state'])
            if row['following'] in ('hit', 'end'):
                if 'xy' in segment:
                    runs.append((segment, row['following'] == 'hit'))
                segment = []
        if segment:
            raise ValueError('Open run')
    return dict(n=len(runs), recovered=sum(ok for _, ok in runs),
                mixed_level=sum('level' in a for a, _ in runs),
                xy=sum(a.count('xy') for a, _ in runs),
                lengths=frequencies(('one', 'two', 'longer'),
                                    ('one' if len(a) == 1 else 'two' if len(a) == 2 else 'longer'
                                     for a, _ in runs)))


def concentrate(rows, group):
    visits = defaultdict(list)
    for r in rows:
        visits[r[group]].append(r)
    failures = [[r for r in rec if r['state'] == 'xy'] for rec in visits.values()]
    n = sorted([len(a) for a in failures if a], reverse=True)
    repeated = [a for a in failures if len({r['walk'] for r in a}) >= 2]
    comparable = [a for a in visits.values() if len({r['walk'] for r in a}) >= 2]
    return dict(units=len(visits), failed_units=len(n), errors=sum(n), top1=sum(n[:1]), top3=sum(n[:3]),
                comparable_units=len(comparable), comparable_marks=sum(map(len, comparable)),
                comparable_errors=sum(r['state'] == 'xy' for a in comparable for r in a),
                repeated_units=len(repeated), repeated_errors=sum(map(len, repeated)))


def directions(rows):
    """Only other walks with the same canonically indexed marker slot count as peers."""
    slots = defaultdict(list)
    for r in rows:
        slots[r['slot']].append(r)
    tally = Counter()
    for r in rows:
        if r['state'] != 'xy':
            continue
        tally['errors'] += 1
        if not r['direction']:
            tally['ambiguous'] += 1
            continue
        peers = [x for x in slots[r['slot']] if x['walk'] != r['walk']]
        if any(x['place'] != r['place'] for x in peers):
            raise ValueError('Mismatched slot')
        repeated = {}
        for d, name in ((1, 'same'), (-1, 'opposite')):
            matches = [x for x in peers if x['direction'] == r['direction']*d]
            repeated[name] = any(x['state'] == 'xy' for x in matches)
            tally[name+'_comparable'] += bool(matches)
            tally[name+'_repeated'] += repeated[name]
        if len({p['direction'] for p in peers}) == 2:
            tally['both_comparable'] += 1
            for name, flag in repeated.items():
                tally[name+'_within_both'] += flag
        tally['no_peer'] += not peers
        tally['both_repeated'] += all(repeated.values())
        tally['any_repeated'] += any(repeated.values())
    return {name: tally[name] for name in (
        'errors', 'ambiguous', 'no_peer', 'same_comparable', 'same_repeated',
        'opposite_comparable', 'opposite_repeated', 'both_comparable', 'same_within_both',
        'opposite_within_both', 'both_repeated', 'any_repeated')}


def diagnose(walks):
    all_rows = [r for w in walks for r in w]
    selected = [w for w in walks if w[0]['multi']]
    multi = [r for w in selected for r in w]
    rows = {'all': all_rows, 'multi': multi, 'single': [r for r in all_rows if not r['multi']]}
    sites = sorted({r['site'] for r in all_rows})
    rows.update({s: [r for r in all_rows if r['site'] == s] for s in sites})
    phases = {k: [r for r in multi if r['phase'] == k] for k in PHASES}
    return dict(groups={k: scores(v) for k, v in rows.items()},
                by_site={s: scores([r for r in multi if r['site'] == s]) for s in sites},
                phases={k: scores(v) | followup(v) for k, v in phases.items()},
                previous_change_overlap=sum(r['also_before'] for r in multi),
                sequence=followup(multi), episodes=episodes(selected),
                concentration={k: concentrate(multi, k) for k in ('walk', 'route', 'place', 'slot', 'edge')},
                direction=directions(multi))
