"""Test whether recent motion is compatible with the available survey.

No nearest-reference oracle. Distance is queried from the independent
pre-magnetic estimate on the currently predicted floor.
"""
from collections import deque
import numpy as np
from scipy.spatial import cKDTree
from field16 import memory


def atlas(bank):
    return {f: cKDTree(np.c_[p.real, p.imag]) for f in np.unique(bank.floor)
            for p in (bank.z[bank.floor == f],)}


def support(index, prior, delta, loc, power):
    """D: mean path-to-survey distance. C: prior-vs-anchor disagreement.
    Include current and previous observations back to 12 seconds.
    """
    n = len(prior)
    if not n or prior.shape != (n, 3) or any(np.shape(x) != (n,) for x in (delta, loc, power)):
        raise ValueError('Unaligned support inputs')
    idx = np.arange(n)
    good = np.isfinite(prior).all(1)
    level = prior[:, 2]
    reset = np.r_[True, np.diff(level) != 0.] | ~good | ~np.r_[False, good[:-1]]
    start = np.maximum.accumulate(np.where(reset, idx, 0))
    j = idx[:, None]-np.arange(0, 25, 2)
    current = (j >= start[:, None]) & good[:, None]
    j = j.clip(0)
    path = np.cumsum(delta)
    z = prior[:, 0]+1j*prior[:, 1]
    trace = z[:, None]-(path[:, None]-path[j])
    observed = np.full(j.shape, 30.)
    for f, tree in index.items():
        keep = (level == f)[:, None] & current
        pts = trace[keep]
        if len(pts):
            observed[keep] = np.minimum(30., tree.query(np.c_[pts.real, pts.imag])[0])
    distance = (observed*current).sum(1)/current.sum(1).clip(1)
    distance[~good] = 30.
    active = current & (power[j] > .12)
    gap = np.where(active, abs(loc[j]-z[j]), 0.).sum(1)/active.sum(1).clip(1)
    return distance, gap


def discount(distance, gap, age, adaptive):
    # No recent Wi-Fi: an independent IMU track itself may have drifted
    # far away. Avoid vetoing a fix solely on that basis.
    stale = np.clip((np.asarray(age)-3.)/15., 0., 1.) if adaptive else 0.
    d = distance/(5.+15.*stale)
    c = gap/(20.+20.*stale)
    return 1./((1.+d*d)*(1.+c*c))


def render(index, prior, age, v, anchors, adaptive):
    loc, power = anchors
    d, c = support(index, prior, v, loc, power)
    return memory.render(prior, age, v, loc, power*discount(d, c, age, adaptive))


class Online:
    def __init__(self, index):
        self.index = index
        self.rows = deque(maxlen=25)
        self.state = memory.Blend()

    def step(self, row, age, delta, point, weight):
        self.rows.append((np.array(row, copy=True), delta, point, weight))
        d, c = support(self.index, *(np.asarray(x) for x in zip(*self.rows, strict=True)))
        w = weight*discount(d[-1], c[-1], age, True)
        return self.state.step(row, age, delta, point, w)
