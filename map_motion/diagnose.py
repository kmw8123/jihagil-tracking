"""Count recovery only on simultaneous measurements, after producing trajectories."""
import numpy as np
from tracking.train import xy
from field16 import prepare
from trail_vote import vote, observations
from uah_trial import compare


def baseline(i):
    a = prepare.load(i)
    x = vote.hypotheses(observations.load(i), a['none'][:, 2], a['velocity'], a['turn'])
    keys = ('instant', 'temporal', 'ranked')
    return tuple(np.hstack([x[key][j] for key in keys]) for j in range(2))


def candidates(t, origin, y, levels, pair, minimum=0.):
    z, conf = pair
    k = t.searchsorted(y[1:, 0], side='right')-1
    if (k < 0).any() or (y[1:, 0]-t[k] > .501).any():
        raise ValueError('Different reference clock')
    ref = xy(y[1:], origin)
    diff = z[k]-(ref[:, 0]+1j*ref[:, 1])[:, None]
    return ((abs(diff) <= 5.) & (conf[k] > minimum) & (levels[k, None] == y[1:, 3, None]))


def count(labels, rows, prior, name, key):
    totals = []
    for i, (_, _, t, origin, y) in labels.items():
        views, _, positions = rows[i]
        old, test = views['prior'], views[name]
        correct = compare.success(compare.evaluate(t, old, y, origin))
        recovered = compare.success(compare.evaluate(t, test, y, origin))
        prev = candidates(t, origin, y, old[:, 2], prior[i]).any(1)
        new = candidates(t, origin, y, test[:, 2], positions[key], .02)
        totals.append(np.c_[correct, recovered, prev, new[:, 0], new.any(1), np.diff(y[:, 3]) != 0])
    a, b, p, top, q, change = np.vstack(totals).T
    masks = dict(all=np.ones(len(a), bool), old_hit=a, old_miss=~a, old_empty=~a & ~p,
                 old_available=~a & p, new_miss=~b, new_empty=~b & ~q, new_available=~b & q,
                 gain=~a & b, loss=a & ~b, change=change)
    return {k:dict(n=int(m.sum()), old=int((m & a).sum()), after=int((m & b).sum()),
                   old_candidates=int((m & p).sum()), grid_top=int((m & top).sum()),
                   grid_candidates=int((m & q).sum()), either=int((m & (p|q)).sum()))
            for k, m in masks.items()}
