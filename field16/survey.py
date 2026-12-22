"""Offline geotags for a TRAINING survey only. Never run on query walks.

The measured endpoints constrain a similarity transform of the relative
inertial path. This uses the later marker and is not a live position fix.
Intermediate positions are estimates for indexing, not new measured labels.
"""
import numpy as np

from tracking.train import xy


def align(t, y, origin, v):
    """Return (complex East+i*North metres, floor, quality) per training tick.

    v[i] is displacement over (t[i] - .5, t[i]]. Markers have columns time
    (seconds), latitude, longitude, floor. Invalid ticks have NaN coordinates
    and floor, quality zero. Exact marker ticks have quality one. Positive
    intermediate weights describe relative support, not probabilities.
    """
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    origin = np.asarray(origin, float)
    v = np.asarray(v, complex)
    if (t.ndim != 1 or v.shape != t.shape or not np.isfinite(t).all()
            or not np.allclose(np.diff(t), .5, rtol=0, atol=1.e-7)
            or y.ndim != 2 or y.shape[1] < 4 or not np.isfinite(y[:, :4]).all()
            or np.any(np.diff(y[:, 0]) <= 0) or np.any(y[:, 3] != np.rint(y[:, 3]))
            or origin.shape != (2,) or not np.isfinite(origin).all()):
        raise ValueError("Expected half-second ticks and ordered survey markers")
    z = np.full(t.shape, complex(np.nan, np.nan))
    floor = np.full(t.shape, np.nan)
    quality = np.zeros(t.shape)
    if not len(t) or not len(y):
        return z, floor, quality

    east, north = xy(y, origin).T
    points = east + 1j*north
    times = y[:, 0]
    clock = np.r_[t[0]-.5, t]
    # A missing or implausible tick invalidates its enclosing span only.
    bad = ~np.isfinite(v) | (abs(v) > 2.)
    step = np.where(bad, 0j, v)
    path = np.r_[0j, np.cumsum(step)]
    arc = np.r_[0., np.cumsum(abs(step))]
    raw = np.interp(times, clock, path)
    length = np.interp(times, clock, arc)
    for i, (a, b) in enumerate(zip(times[:-1], times[1:])):
        duration = b-a
        if (y[i, 3] != y[i+1, 3] or duration > 60.
                or a < clock[0]-1.e-7 or b > clock[-1]+1.e-7):
            continue
        left = t.searchsorted(a, side="right")
        right = t.searchsorted(b, side="left")
        if right <= left:
            continue
        # Include the partial final IMU interval when b falls between ticks.
        segment = slice(left, right+1)
        chord = points[i+1]-points[i]
        delta = raw[i+1]-raw[i]
        distance = length[i+1]-length[i]
        # Short, nearly closed loops have no reliable orientation from
        # endpoints. Do not replace them with a straight line through a wall.
        if (bad[segment].any() or abs(chord) < 1. or abs(chord) > 3.5*duration
                or abs(delta) < max(.75, .25*distance)):
            continue
        rotation_scale = chord/delta
        scale = abs(rotation_scale)
        if (not .5 <= scale <= 1.8 or
                np.max(abs(step[segment]))*scale > 2.):
            continue
        ix = slice(left, right)
        z[ix] = points[i] + (path[1:][ix]-raw[i])*rotation_scale
        floor[ix] = y[i, 3]
        # Penalize time and walked length away from either anchor. Poor
        # closure, strong bending and scale changes matter most mid-span.
        elapsed = np.minimum(t[ix]-a, b-t[ix])
        along = arc[1:][ix]-length[i]
        depth = np.minimum(along, distance-along).clip(0.) * scale
        bend = max(0., 1.-abs(delta)/distance)
        cost = (.025*elapsed + .04*depth + .06*elapsed*bend
                + 4.*elapsed/duration*abs(np.log(scale)))
        quality[ix] = 1./(1.+cost)

    k = t.searchsorted(times)
    inside = np.flatnonzero((k < len(t)) & (t[k.clip(max=len(t)-1)] == times))
    z[k[inside]] = points[inside]
    floor[k[inside]] = y[inside, 3]
    quality[k[inside]] = 1.
    return z, floor, quality


def withheld(t, y, origin, v):
    """Diagnostic on internal same-floor survey markers, one hidden at a time.

    Compare at the precise marker time using two estimated grid neighbours.
    Return [eligible count, rows of (linear metres, aligned metres)]. Excluded
    spans do not enter either error statistic. No interpolation is ground truth.
    """
    rows = []
    eligible = 0
    east, north = xy(y, origin).T
    points = east + 1j*north
    for j in range(1, len(y)-1):
        if not y[j-1, 3] == y[j, 3] == y[j+1, 3]:
            continue
        eligible += 1
        a, b, c = y[j-1:j+2, 0]
        z, floor, q = align(t, y[[j-1, j+1]], origin, v)
        k = t.searchsorted(b)
        if k >= len(t):
            continue
        i = k if t[k] == b else k-1
        if (i < 0 or min(q[i], q[k]) <= 0. or floor[i] != floor[k]
                or t[i] < a or t[k] > c):
            continue
        estimate = np.interp(b, t[i:k+1], z[i:k+1])
        line = points[j-1] + (points[j+1]-points[j-1])*(b-a)/(c-a)
        rows.append((abs(line-points[j]), abs(estimate-points[j])))
    return eligible, np.asarray(rows, float).reshape(-1, 2)


def main():
    """Aggregate diagnostic restricted to six existing UAH training caches."""
    from uah_trial import calibration, development, survey
    from outage import rotations
    meta = development.ready()
    values, qualities = [], []
    eligible = 0
    for pair in survey.ALL:
        a = development.load(pair, meta)
        t, y, origin = a["t"], a["reference"], a["origin"]
        turn = rotations.load(pair, t)
        v = abs(calibration.load(pair)["v"])*np.exp(1j*(turn.cumsum()-.5*turn))
        qualities.append(align(t, y, origin, v)[2])
        n, errors = withheld(t, y, origin, v)
        eligible += n
        values.append(errors)
    q = np.concatenate(qualities)
    errors = np.vstack(values)
    print("Training ticks valid/total", int((q > 0).sum()), len(q))
    print("Withheld scored/eligible", len(errors), eligible)
    for name, x in zip(("linear", "aligned"), errors.T):
        print(name, "MAE, median, p90, <=3m, <=5m",
              *np.round([x.mean(), np.median(x), np.percentile(x, 90)], 4),
              int((x <= 3.).sum()), int((x <= 5.).sum()))


if __name__ == "__main__":
    main()
