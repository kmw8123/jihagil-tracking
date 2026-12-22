"""Query a different survey using relative magnetic signatures and turns.

Inputs are 11 metre-spaced observations. No XY, floor, current tracker
estimate, route ID, device or clock index occurs in the feature vectors.
"""
import numpy as np
from field16 import sequence, model


def centre(trail):
    field = np.asarray(trail.mag[:, :, :2], float)
    change = field - field.mean(1, keepdims=True)
    scale = np.sqrt(np.mean(change**2, axis=1, keepdims=True)+16.)
    return change/scale, scale[:, 0]


def key(trail):
    field, _ = centre(trail)
    h = trail.line[:, 2::2].astype(complex)
    return np.column_stack((field.reshape(len(h), 22), .18*h.real, .18*h.imag))


def pairs(x, y, keys, count=32):
    """Tie-break by reference order to make online and chunked output agree."""
    a, b = keys
    if not len(b):
        return
    for start in range(0, len(a), 96):
        u = a[start:start+96]
        d2 = np.maximum(0., (u*u).sum(1)[:, None]+(b*b).sum(1)-2.*(u @ b.T))
        d2 = np.round(d2, 7)
        n = min(count, len(b))
        top = np.argpartition(d2, n-1, axis=1)[:, :n]
        cutoff = np.take_along_axis(d2, top, axis=1).max(1)
        for k in np.flatnonzero((d2 <= cutoff[:, None]).sum(1) > n):
            top[k] = np.argsort(d2[k], kind='stable')[:n]
        order = np.argsort(np.take_along_axis(d2, top, axis=1), axis=1, kind='stable')
        top = np.take_along_axis(top, order, axis=1)
        i = np.arange(len(u))[:, None]
        yield i[:, 0]+start, top, d2[i, top]


def descriptors(x, y, rows, indices, distance):
    """Only pair differences, within-window amplitude, angle and curve shape."""
    n, k = indices.shape
    ix = np.repeat(rows, k)
    j = indices.ravel()
    a, sa = centre(x.select(ix))
    b, sb = centre(y.select(j))
    feats = [distance.reshape(-1, 1), np.minimum(sa, sb), np.maximum(sa, sb),
             abs(np.log(sa/sb))]
    for u, v in [(a, b), (np.diff(a, axis=1), np.diff(b, axis=1))]:
        diff = abs(u-v)
        feats.extend([diff.mean(1), diff.max(1), diff[:, :4].mean(1),
                      (u*v).mean(1), ((u-v)**2).mean(1),
                      abs(u.mean(1)-v.mean(1))])
    u, v = x.line[ix].astype(complex), y.line[j].astype(complex)
    angle = sequence.unit(u[:, 2:])*sequence.unit(v[:, 2:]).conj()
    residual = abs(np.angle(angle*sequence.unit(angle.sum(1))[:, None].conj()))
    h = abs(np.angle(angle))
    shape = np.column_stack((h.mean(1), h.std(1), h[:, -1], residual.mean(1),
                             abs(u-v).mean(1), abs(u[:, -1]-v[:, -1]),
                             abs(abs(u)-abs(v)).mean(1), abs(u[:, -1]), abs(v[:, -1])))
    return np.round(np.column_stack(feats+[shape]), 4).astype('f4')


def simulate(net, x, y, keys):
    for rows, idx, d2 in pairs(x, y, keys):
        kernel = .3*np.exp(-d2/4.)
        feats = descriptors(x, y, rows, idx, d2)
        score = net.predict(feats).reshape(idx.shape).clip(0., 1.)
        yield rows, idx, kernel, score


def apply(net, x, bank, keys, out):
    for rows, idx, kernel, score in simulate(net, x, bank.trail, keys):
        ticks = x.tick[rows]
        out['z'][ticks, :idx.shape[1]] = bank.z[idx]
        out['relative'][ticks, :idx.shape[1]] = kernel
        out['transfer'][ticks, :idx.shape[1]] = score


def empty(n):
    return dict(z=np.zeros((n, 32), complex), relative=np.zeros((n, 32)),
                transfer=np.zeros((n, 32)))


def lookup(net, bank, field, relative, heading, quality, levels):
    if not len(levels) or any(len(u) != len(levels) for u in (field, relative, heading, quality)):
        raise ValueError('Clock mismatch')
    trail = sequence.profile(field, relative, heading, quality)
    good = np.isfinite(field).all(1)
    new = np.flatnonzero(np.r_[True, (np.diff(levels) != 0) | ~good[:-1]])
    safe = model.within_level(np.cumsum(abs(relative)), new)
    out = empty(len(levels))
    for level in np.unique(bank.floor):
        y = bank.level(level)
        selected = (levels[trail.tick] == level) & safe[trail.tick]
        x = trail.select(selected)
        if len(x.tick):
            apply(net, x, y, (key(x), key(y.trail)), out)
    return out
