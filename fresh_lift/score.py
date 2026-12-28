"""Compare paired events after sealing both sets of predictions."""
from pathlib import Path

import numpy as np

from lift_causal import run as base
from lift_inertial import run, review
from lift_inertial.signals import prior, require


def totals(records, truth, people, activities):
    up = np.array([any(sign == 1 for _, sign in r) for r in records])
    down = np.array([any(sign == -1 for _, sign in r) for r in records])
    first = np.array([r[0][1] if r else 0 for r in records])
    missed = ~(up | down)
    wrong = ((truth == 1) & down) | ((truth == -1) & up)
    good = (~missed) & (~wrong) & (truth != 0)
    other = (truth == 0) & ~missed

    def counts(m):
        return dict(n=int(m.sum()), participants=len(set(people[m])),
                    correct_direction_only=int(good[m].sum()),
                    opposite_at_least_once=int(wrong[m].sum()), omitted=int(missed[m].sum()))

    riding = truth != 0
    return dict(totals=dict(elevator=int(riding.sum()), other=int((~riding).sum()),
                            correct_direction_only=int(good.sum()),
                            opposite_at_least_once=int(wrong.sum()),
                            omitted=int(missed[riding].sum()), false_alarm=int(other.sum())),
                up=counts(truth == 1), down=counts(truth == -1),
                both=int((riding & up & down).sum()),
                first=dict(correct=int((first[riding] == truth[riding]).sum()),
                           wrong=int((first[riding] == -truth[riding]).sum()),
                           omitted=int(missed[riding].sum())),
                other={str(k): [int(other[m].sum()), int(m.sum())]
                       for k in np.unique(activities[~riding])
                       for m in [(activities == k) & (~riding)]})


def timing(left, right, truth):
    def first(values):
        return np.array([r[0][0] if r else np.nan for r in values])
    a, b = first(left), first(right)
    both = np.isfinite(a) & np.isfinite(b)
    require(not ((b < a) | (~np.isfinite(a) & np.isfinite(b))).any(), 'Unsupported timing')
    def clean(rows):
        return np.array([bool(r) and sign != 0 and all(d == sign for _, d in r)
                         for r, sign in zip(rows, truth, strict=True)])
    before, after = clean(left), clean(right)

    def quantile(t, q):
        return int(round(np.quantile(t, q) * 1000)) if len(t) else None

    def latency(mask):
        delta = b[mask] - a[mask]
        return dict(paired=int(mask.sum()), delayed=int((delta > 0).sum()),
                    p50BeforeMs=quantile(a[mask], .5), p50AfterMs=quantile(b[mask], .5),
                    p50DeltaMs=quantile(delta, .5), p95DeltaMs=quantile(delta, .95),
                    maxDeltaMs=quantile(delta, 1))

    def group(m):
        return dict(first=latency(m & both), clean=latency(m & before & after),
                    firstLost=int((m & np.isfinite(a) & ~np.isfinite(b)).sum()),
                    correctLost=int((m & before & ~after).sum()),
                    correctGained=int((m & ~before & after).sum()))
    return dict(up=group(truth == 1), down=group(truth == -1), other=group(truth == 0),
                lifts=group(truth != 0), beforeTicks=sum(map(len, left)),
                afterTicks=sum(map(len, right)))


def report(rows, lockfile, outfile):
    root = Path(__file__).resolve().parent
    seal = review.read(root/lockfile)
    require(seal['signatures'] == {k: base.signature(v) for k, v in rows.items()},
            'Unsealed development predictions')
    _, y, who, activity = prior.rows('validation', prior.assignment())
    t = run.directions(y)
    require(len(t) == 943 and len(set(who)) == 21 and len(set(who[t != 0])) == 3, 'Cohort')
    result = {}
    old = review.read(base.REPORT)
    for m in base.SCENARIOS:
        result[m] = {}
        for policy in base.POLICIES:
            streams = {k: [r[policy] for r in group[m]] for k, group in rows.items()}
            scores = {k: totals(v, t, who, activity) for k, v in streams.items()}
            if seal['reference'] or m == 'missing':
                require(scores['reference'] == old['results'][m]['all']['policies'][policy],
                        'Legacy counts')
            scores['timing'] = timing(streams['reference'], streams['fresh'], t)
            result[m][policy] = scores
    run.save(root/outfile, dict(lock=review.stamp(root/lockfile),
                                scoreSource=review.stamp(root/'score.py'),
                                fieldVerified=False, independentTest=False, deployed=False,
                                results=result))
    primary = result['observed']['wait']
    print('Wait', primary['reference']['totals'], primary['fresh']['totals'],
          primary['timing']['lifts'])
