"""Causal delay classifier and nine action proposals, before the second ranker."""

import numpy as np
from scipy.signal import lfilter
from scipy.special import expit, softmax


def measurements(d, i, z, acc, origin):
    if not len(i):
        return None
    x = np.cumsum(d) + origin
    t = i * 0.5
    obs = np.diff(z, prepend=origin)
    u = x[i]
    dt = np.diff(t, prepend=0)
    dv = np.diff(u, prepend=origin)

    def corr(a, b):
        return (a * b.conjugate()).real / (abs(a) * abs(b) + 1.0)

    def proj(a, b):
        return (a * b.conjugate()).real / (abs(b) + 0.1)

    def ema(y, r=0.24):
        return lfilter([r], [1.0, r - 1], y) / lfilter([r], [1.0, r - 1], np.ones(len(i)))

    # Instantaneous, recent and slow device responses under the same inertial history.
    b = [
        acc,
        dt,
        abs(dv),
        abs(obs),
        corr(dv, obs),
        ema(corr(dv, obs)),
        ema(np.minimum(12, abs(obs - dv))),
        ema(abs(obs) < 0.05),
        ema(abs(obs) / np.maximum(1.0, dt)),
    ]
    for k in (8, 24, 56):
        short = x[i] - x[np.maximum(0, i - k)]
        b.extend(
            [abs(short), corr(short, obs), proj(u - z, short), ema(np.clip(proj(u - z, short), -30, 30))]
        )
    for alpha in (0.055, 0.024):
        slow = lfilter([alpha], [1.0, alpha - 1], x - origin) + origin
        dy = np.diff(slow[i], prepend=origin)
        b.extend(
            [
                corr(obs, dy),
                ema(corr(obs, dy)),
                ema(np.minimum(12, abs(obs - dy)) - np.minimum(12, abs(obs - dv))),
            ]
        )
    for a in (2, 5, 10):
        h = np.maximum(0, np.arange(len(i)) - a)
        w = z - z[h]
        v = u - u[h]
        b.extend([corr(w, v), abs(v), abs(w), proj(w - v, v)])
    return np.column_stack(b).astype("f")


class Response:
    def __init__(self, st):
        self.m = st.response
        self.lib = st.lib

    def prob(self, x):
        x = np.ascontiguousarray(x, "f")
        m = self.m
        if x.ndim != 2 or x.shape[1] != len(m["mirror"]):
            raise ValueError("invalid response features")
        z = np.empty(len(x), "d")
        off = m["offset0"]
        trees = m["tree0"]
        self.lib.forest(
            len(x),
            x.shape[1],
            x.ctypes.data,
            len(off) - 1,
            off.ctypes.data,
            trees.ctypes.data,
            m["start0"].item(),
            z.ctypes.data,
        )
        return expit(z)

    def trust(self, b):
        i = np.flatnonzero(b[:, 15] > 0)
        if not len(i):
            return np.zeros(len(b))
        x = measurements(
            b[:, 0] + 1j * b[:, 1], i, b[i, 13] + 1j * b[i, 14], b[i, 15], b[0, 17] + 1j * b[0, 18]
        )
        prob = self.prob(x)
        j = np.arange(len(b))
        k = np.maximum(0, np.searchsorted(i, j, side="right") - 1)
        age = j - i[k]
        return np.where(age < 0, 0.0, prob[k] * np.exp(-np.maximum(0.0, age - 20.0) / 45.0))


def candidates(g, b):
    n = len(b)
    j = np.arange(n)
    d = b[:, 0] + 1j * b[:, 1]
    z = g["xy"][b[:, 9].astype(int)]
    anchor = np.maximum.accumulate(np.where(b[:, 12] > 0, j, 0))
    speed = abs(d)
    along = np.cumsum(speed)
    integral = np.cumsum(d)
    # Convert fluctuations about the recent direction back into walked distance.
    t = np.maximum(j - 5, anchor)
    mean = integral - integral[t]
    conf = abs(mean) / (along - along[t] + 0.01)
    motion = np.where(conf > 0.65, mean / np.maximum(abs(mean), 1.0e-5) * speed, d)
    m = np.cumsum(motion)
    delta = []
    for window in (12, 32, 64, 112):
        h = np.maximum(j - window, anchor)
        v = integral - integral[h]
        a = along - along[h]
        u = m - m[h]
        proj = z - z[h]
        # Estimate along-track displacement. Average the recent mapped and inertial
        # directions only when they agree, preserving turns when the marker is stuck.
        unit = v / np.maximum(0.001, abs(v))
        forward = (proj * unit.conj()).real
        stable = np.clip((abs(v) / (a + 0.05) - 0.52) / 0.32, 0, 1)
        unit2 = proj / np.maximum(0.001, abs(proj))
        axis = unit + np.clip((forward - 0.3 * a) / (0.5 * a + 0.01), 0, 1) * unit2
        axis /= np.maximum(0.001, abs(axis))
        shortfall = a - forward
        smooth = ((u - proj) * axis.conj()).real
        normal = v - proj
        delta.append(
            np.c_[
                stable * shortfall * axis,
                stable * np.maximum(0, shortfall) * axis,
                smooth * axis,
                normal,
                stable * (abs(v) * 1.10 - forward) * axis,
                stable * (a - abs(proj)) * axis,
            ]
        )
    return np.stack(delta, axis=1)


def stats(d, k):
    # Translation and rotation invariant. Distinguish rapid jitter from coherent curves.
    def window(v):
        s = np.cumsum(v)
        return s - s[np.maximum(np.arange(len(v)) - k, 0)]

    length = window(abs(d))
    turn = d * np.roll(d, 1).conj()
    turn[0] = 0
    active = abs(turn) > 0.0064
    a = turn / np.maximum(abs(turn), 0.001)
    n = np.maximum(window(active), 1)
    jitter = window(np.where(active, 1 - a.real, 0.0)) / n
    rotation = abs(window(np.where(active, a.imag, 0.0)) / n)
    return np.c_[np.ones(len(d)), jitter, rotation, jitter**2, np.sqrt(jitter.clip(0))], length


def proposals(g, b, weights):
    c = candidates(g, b)
    d = b[:, 0] + 1j * b[:, 1]
    N = len(b)
    z = g["xy"][b[:, 9].astype(int)]
    j = np.arange(N)
    anchor = np.maximum.accumulate(np.where(b[:, 12] > 0, j, 0))
    path = np.cumsum(d)
    length = np.cumsum(abs(d))
    drift = []
    diff = []
    for i, k in enumerate((12, 32, 64, 112)):
        h = np.maximum(j - k, anchor)
        v = path - path[h]
        L = length - length[h]
        actual = z - z[h]
        u = v / np.maximum(abs(v), 1.0e-4)
        forward = (actual * u.conjugate()).real
        axis = u + actual / np.maximum(abs(actual), 1.0e-4) * np.clip(
            (forward - 0.3 * L) / (0.5 * L + 0.01), 0, 1
        )
        axis /= np.maximum(0.001, abs(axis))
        mask = np.clip((abs(v) / (L + 0.05) - 0.52) / 0.32, 0, 1)
        x, _ = stats(d, k)
        reduction = np.clip(x @ weights, 0.0, 0.17)
        residual = abs(v) / (1.0 - reduction) - forward
        drift.append(mask * residual * axis)
        diff.append(mask * abs(v) * axis)
    # A zero intercept prevents displacement when there is no walk. Limit large corrections
    # when the inertial path points in a direction the graph does not support.
    p = 0.25 * drift[1] + 0.55 * drift[2] + 0.20 * drift[3]
    inc = 0.25 * diff[1] + 0.55 * diff[2] + 0.20 * diff[3]
    estimates = {
        "local": 0.65 * c[:, 1, 1],
        "course": 0.64 * p,
        "distance": 0.64 * (p + 0.075 * inc),
        "short": 0.8 * c[:, 1, 4],
        "blend": 0.7 * (0.45 * c[:, 1, 4] + 0.55 * c[:, 2, 4]),
        "long": 0.65 * c[:, 2, 4],
    }
    return (
        {k: x * np.minimum(1.0, 10.0 / np.maximum(0.01, abs(x))) for k, x in estimates.items()},
        z,
        g["floor"][b[:, 9].astype(int)],
    )


def alternatives(st, b, response, w):
    opts, z, f = proposals(st.g, b, w)
    prob = response.trust(b)
    d = b[:, 0] + 1j * b[:, 1]
    j = np.arange(len(d))
    h = np.maximum(np.maximum.accumulate(np.where(b[:, 12] > 0, j, 0)), j - 16)
    u = d.cumsum()
    v = u - u[h]
    forward = v / np.maximum(abs(v), 0.1)

    # Only correct forward on consistent motion. The secant along the corridor
    # is less sensitive to yaw noise than a single device heading.
    def positive(v):
        dot = (v * forward.conjugate()).real
        return np.where(dot > 0, v, 0j)

    strength = np.clip((prob - 0.22) / 0.60, 0.0, 1.0)
    anchored = positive(opts["long"])
    short = positive(opts["blend"])
    # A delay is most costly if the cloud has followed the lagging radio rather
    # than the moving pedestrian. Retain uncertainty after short radio gaps.
    delta = z - z[h]
    gap = abs(v) - (delta * forward.conjugate()).real
    motion = abs(v) / np.maximum(0.1, np.cumsum(abs(d)) - np.cumsum(abs(d))[h])
    correction = (
        np.clip(0.45 * gap + 0.14 * abs(v), 0.0, 5.0) * forward * np.clip((motion - 0.65) / 0.25, 0, 1)
    )
    qs = {
        "base": 0.0 * z,
        "conditional": strength * opts["blend"],
        "forward": strength * anchored,
        "short": strength * short,
        "margin": strength * (anchored * 0.57 + correction),
        "course": strength * (positive(opts["course"]) * 0.65 + correction),
        "cautious": strength * 0.65 * short,
    }
    return qs, z, f


def limit(a, m):
    return a * np.minimum(1.0, m / np.maximum(0.01, abs(a)))


def expand(shared, distinct, ij):
    ii, jj = ij
    return np.column_stack((shared[ii], distinct[ii, jj])).astype("f", copy=False)


class Proposals:
    def __init__(self, tracker):
        self.st = tracker
        self.response = Response(tracker)
        self.weights = tracker.course

    def make(self, b):
        st = self.st
        q, z, f = alternatives(st, b, self.response, self.weights)
        prob = self.response.trust(b)
        n = len(b)
        j = np.arange(n)
        b[:, 9].astype(int)
        d = b[:, 0] + 1j * b[:, 1]
        u = d.cumsum()
        dist = abs(d).cumsum()
        anchor = np.maximum.accumulate(np.where(b[:, 12] > 0, j, 0))
        prev = lambda k: np.maximum(anchor, j - k)
        v = u - u[prev(12)]
        last = np.maximum.accumulate(np.where(abs(v) > 0.35, j, 0))
        forward = v[last] / np.maximum(0.001, abs(v[last]))
        recent = u - u[prev(32)]
        displacement = z - z[prev(32)]
        residual = recent - displacement
        cloud = st.g["xy"][b[:, 4].astype(int)]
        cloud = np.where(st.g["floor"][b[:, 4].astype(int)] == f, cloud, z)
        prior = b[:, 2] + 1j * b[:, 3]
        fix = np.maximum.accumulate(np.where(b[:, 15] > 0, j, 0))
        gps = b[:, 13] + 1j * b[:, 14]
        gps = gps.copy()
        gps[0] = z[0]
        moved = gps[fix] + u - u[fix] - z
        gap = recent * 1.08 - displacement
        along = (gap * forward.conj()).real
        # Generate alternatives even when the previous latency classifier is uncertain.
        p12 = prev(14)
        short = u - u[p12]
        ahead = short * 1.08 - z + z[p12]
        short = limit(forward * np.maximum(0.0, (ahead * forward.conj()).real) * 0.9, 5.0)
        long = limit(forward * np.maximum(0.0, along) * 0.82, 10.0)
        side = (residual * forward.conj()).imag * 1j * forward
        back = (
            forward * np.minimum(0.0, ((u - u[prev(52)] - z + z[prev(52)]) * forward.conj()).real) * 0.70
        )
        radio = 0.6 * (prior - z) + 0.4 * moved
        spans = [
            0.0 * z,
            short,
            long,
            q["margin"],
            limit(residual * 0.67, 9.0),
            limit(radio * 0.58, 10.0),
            limit(cloud - z, 12.0),
            limit(side * 0.60, 7.0),
            limit(back, 8.0),
        ]
        delta = np.stack(spans, axis=1)
        allowed = (
            (j - anchor >= 3) & (abs(u - u[prev(5)]) > 0.23) & (abs(b[:, 19] - b[prev(6), 19]) < 0.96)
        )
        delta[~allowed] = 0.0
        delta[j - fix > 36, 5] = 0.0
        mag = abs(delta)
        # Relative axes eliminate the map's global bearing. Mirror the cross-track
        # components implicitly through unsigned values and projection onto the action.
        unit = delta / np.maximum(0.05, mag)
        cols = []
        common = []

        def sc(*args):
            common.extend(args)

        def dot(ref):
            direction = ref * forward.conj()
            sc(direction.real, abs(direction.imag))
            cols.append((ref[:, None] * unit.conj()).real)

        sc(
            abs(d),
            np.minimum(1.0, (j - anchor) / 80.0),
            np.minimum(2.0, (j - fix) / 20.0),
            b[fix, 15] / 10.0,
            b[fix, 16],
            prob,
            abs(b[:, 19] - b[prev(10), 19]),
            (fix == 0).astype(float),
        )
        for ref in [prior - z, cloud - z, moved]:
            dot(ref)
        for k in (6, 16, 32, 64, 104):
            h = prev(k)
            step = u - u[h]
            walk = z - z[h]
            dl = dist - dist[h]
            sc(
                dl / np.maximum(1, j - h),
                abs(step) / (dl + 0.05),
                dl - abs(walk),
                abs(walk - step),
                abs(step) - abs(walk),
            )
            dot(step - walk)
            if k >= 16:
                dot(gps[fix] - gps[fix[h]] - (u[fix] - u[fix[h]]))
        cols.extend(
            [
                mag,
                (unit * forward[:, None].conj()).real,
                abs((unit * forward[:, None].conj()).imag),
                (delta * forward[:, None].conj()).real,
                abs((delta * forward[:, None].conj()).imag),
            ]
        )
        for ref in [prior - z, cloud - z, moved, residual]:
            cols.append(abs(ref[:, None]) - abs(delta - ref[:, None]))
        shared = np.column_stack(common).astype("f")
        distinct = np.stack(cols, axis=-1).astype("f")

        # Signed compression limits the influence of hundreds of metres of drift.
        def compact(a):
            return np.sign(a) * np.log1p(abs(a))

        return (compact(shared), compact(distinct), delta, z, f)


def forward(x, w):
    a = np.clip((x - w["center"]) / w["scale"], -6.0, 6.0)
    b = np.maximum(0, a @ w["a"] + w["u"])
    c = np.maximum(0, b @ w["b"] + w["v"])
    z = c @ w["c"] + w["w"]
    p = np.column_stack([softmax(z[:, :3], axis=1), softmax(z[:, 3:6], axis=1), expit(z[:, 6:])])
    return p, a, b, c


def predict(pack, model):
    shared, distinct, delta, z, f = pack
    mask = abs(delta) > 0.45
    mask[:, 0] = True
    ij = np.nonzero(mask)
    dense = np.zeros((*mask.shape, 8), "f")
    dense[ij] = forward(expand(shared, distinct, ij), model)[0]
    return dense


def decide(pack, p, risk, threshold):
    _, _, delta, z, f = pack
    # Terms compare the predicted hit probabilities against the incumbent.
    rank = 0.60 * (p[:, :, 3] - risk * p[:, :, 4]) + 0.4 * (p[:, :, 6] - p[:, 0:1, 6])
    rank += 0.19 * (p[:, :, 7] - p[:, 0:1, 7]) + 0.115 * (p[:, :, 0] - risk * p[:, :, 1])
    # Require brief corroboration, without ever smoothing across a floor change.
    prev = np.vstack([rank[:1], rank[:-1]])
    score = np.where((np.diff(f, prepend=f[0]) == 0)[:, None], 0.68 * rank + 0.32 * prev, rank)
    eligible = abs(delta) > 0.45
    score[~eligible] = -1.0e4
    j = np.arange(len(z))
    k = score.argmax(1)
    winner = score[j, k]
    choice = np.where(winner > threshold, k, 0).astype("i")
    return delta[j, choice], dict(
        choice=choice,
        benefit=p[j, k, 0],
        harm=p[j, k, 1],
        challenger=z + delta[j, k],
        hit5=p[j, choice, 6],
        confidence=winner,
    )
