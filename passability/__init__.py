"""Measure support of same-floor segments by existing private drawing rasters."""
import numpy as np

STEP = .25
MARGIN = .70


def load(site):
    """Load verified drawing caches. No downloads or atlas rebuilds are performed."""
    from wall_field import atlas
    if site == '2025':
        return {}
    if site not in atlas.YEARS:
        raise ValueError('Unknown site')
    meta = atlas.c.load('atlas')
    if meta['source'] != atlas.version():
        raise ValueError('Drawing source changed')
    return atlas.load(site, 4, meta)


def _pixels(layer, z):
    # The atlas uses (column, row) and local east + i*north, both in metres.
    frame = layer.frame
    with np.errstate(over='ignore', invalid='ignore'):
        u = np.rint(z.real*frame[0, 0]+z.imag*frame[1, 0]+frame[2, 0])
        v = np.rint(z.real*frame[0, 1]+z.imag*frame[1, 1]+frame[2, 1])
    h, w = layer.raw.shape
    valid = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    return u, v, valid


def _sample(layer, a, b, step, margin):
    # A raster is convex in drawing coordinates. Both endpoints must fall inside.
    n = len(a)
    distance = abs(b-a)
    intervals = np.ceil(distance/step)
    if not np.isfinite(intervals).all() or np.any(intervals > 1_000_000):
        raise ValueError('Excessive sampling density')
    intervals = intervals.astype(np.int64)
    count = intervals+1
    ends = count.cumsum()
    starts = ends-count
    hits = np.zeros(n, np.int64)
    peak = np.zeros(n)
    terminal = np.zeros(n)
    for first in range(0, int(ends[-1]), 65536):
        j = np.arange(first, min(first+65536, ends[-1]))
        ix = np.searchsorted(ends, j, side='right')
        rank = j-starts[ix]
        final = rank == intervals[ix]
        pos = a[ix]+(b[ix]-a[ix])*(rank/intervals[ix].clip(1))
        pos[final] = b[ix[final]]
        u, v, ok = _pixels(layer, pos)
        if not ok.all():
            raise ValueError('Inconsistent drawing extent')
        d = abs(layer.raw[v.astype(np.intp), u.astype(np.intp)]-pos)
        np.add.at(hits, ix, d > margin)
        np.maximum.at(peak, ix, d)
        terminal[ix[final]] = d[final]
    return hits/count, peak, terminal


def segments(layers, level, start, end, *, step=STEP, margin=MARGIN):
    """Broadcast a level and complex endpoints, returning arrays of the same shape.

    Coordinates use the site's local metric origin. Pass NaN for a floor change.
    valid is false and all numeric measures NaN outside the drawing or with
    missing input. outside is a sample fraction, never a wall crossing verdict.
    """
    if not (np.isfinite(step) and step > 0 and np.isfinite(margin) and margin >= 0):
        raise ValueError('Invalid spacing or margin')
    f, a, b = np.broadcast_arrays(np.asarray(level, float), np.asarray(start, complex),
                                  np.asarray(end, complex))
    shape = f.shape
    f, a, b = f.ravel(), a.ravel(), b.ravel()
    good = np.isfinite(f) & np.isfinite(a) & np.isfinite(b)
    valid = np.zeros(len(f), bool)
    values = np.full((3, len(f)), np.nan)
    for floor, layer in layers.items():
        ix = np.flatnonzero(good & (f == floor))
        if not len(ix):
            continue
        ix = ix[_pixels(layer, a[ix])[2] & _pixels(layer, b[ix])[2]]
        if not len(ix):
            continue
        valid[ix] = True
        values[:, ix] = _sample(layer, a[ix], b[ix], step, margin)
    return dict(valid=valid.reshape(shape), outside=values[0].reshape(shape),
                max_m=values[1].reshape(shape), end_m=values[2].reshape(shape))
