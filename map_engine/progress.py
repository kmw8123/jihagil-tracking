"""Directed distance from each inferred landing and speed correction."""

from functools import lru_cache
from types import SimpleNamespace

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .fixes import points


def _inputs(raw, obs, steps):
    u = np.asarray(raw, np.complex128)
    if u.ndim != 1 or not len(u) or not np.isfinite(u).all():
        raise ValueError("raw")
    n = len(u)
    k = np.asarray(obs["index"])
    g = np.asarray(obs["z"], np.complex128)
    a = np.asarray(obs["acc"], float)
    if k.ndim != 1 or (len(k) and k.dtype.kind not in "iu") or a.shape != k.shape or g.shape != k.shape:
        raise ValueError("observation shape")
    k = k.astype(int)
    if np.any((k < 0) | (k >= n)) or np.any(np.diff(k) <= 0):
        raise ValueError("observation time")
    if not (np.isfinite(g).all() and np.isfinite(a).all()) or np.any(a <= 0):
        raise ValueError("observation values")
    s = np.full(n, np.nan) if steps is None else np.asarray(steps, float)
    if s.shape != (n,) or np.isinf(s).any() or np.any(s < 0):
        raise ValueError("steps")
    # The start is a point, not an interval. Do not learn from its counter.
    have = np.isfinite(s)
    have[0] = False
    return u, k, g, a, np.where(have, s, 0.0), have


def _sum(x, w):
    c = np.cumsum(x, dtype=float)
    return c - np.r_[np.zeros(min(len(x), w)), c[:-w]]


def _learn(u, k, g, a, s, have, distance):
    """Fit decayed GPS / odometry ratio, speed mean, and length-vs-cadence regression.

    A segment is consumed only on receipt of its end. Normal equations are
    evaluated by weighted cumulative sufficient statistics, not a full-walk fit.
    """
    n = len(u)
    # Default estimates in the absence of any suitable segment.
    if len(k) < 2:
        return np.ones(n), np.full(n, 1.25), np.full(n, 0.69), np.full(n, 0.18), np.zeros(n), np.zeros(n)
    # Longer chords for less reliable position measurements.
    target = np.clip(1.6 * a, 8.0, 28.0)
    j = np.searchsorted(k, k - 2 * target, side="right") - 1
    begin = k[np.maximum(j, 0)]
    left = np.maximum(j, 0)
    seconds = np.maximum((k - begin) * 0.5, 1.0)
    age = np.minimum(0.5 * np.diff(k, prepend=k[0]), seconds)
    du = u[k] - u[begin]
    dg = g - g[left]
    ud = np.abs(du)
    gd = np.abs(dg)
    noise = 0.5 * (a + a[left])

    def segment(v):
        c = np.cumsum(v, dtype=float)
        return c[k] - c[begin]

    walked = segment(distance)
    step_count = segment(s)
    step_coverage = segment(have) / (2.0 * seconds)
    # A frozen endpoint cannot contribute new independent distance evidence.
    fresh = np.abs(np.diff(g, prepend=g[0])) > 0.25
    straight = ud / np.maximum(walked, 0.05)
    agreement = (du * dg.conj()).real / np.maximum(ud * gd, 0.05)
    ratio = gd / np.maximum(ud, 0.05)
    speed = gd / seconds
    valid = (
        (j >= 0)
        & fresh
        & (seconds <= 40.0)
        & (ud >= 4.0)
        & (gd >= np.maximum(4.0, 0.75 * noise))
        & (agreement > 0.80)
        & (straight > 0.86)
        & (noise < 28.0)
        & (ratio > 0.55)
        & (ratio < 1.75)
        & (speed > 0.35)
        & (speed < 3.2)
    )
    # Penalize overlapping windows, broad error radii, large relative shifts and turns.
    quality = (
        (gd / (gd + noise)) ** 2
        * np.clip((straight - 0.82) / 0.18, 0.0, 1.0)
        * np.clip((agreement - 0.7) / 0.3, 0.0, 1.0)
    )
    w = valid * quality * np.minimum(age, 10.0) / 8.0
    c = step_count / seconds
    length = gd / np.maximum(step_count, 1.0)
    ws = w * (
        (step_coverage > 0.98)
        & (step_count >= 8.0)
        & (c > 0.75)
        & (c < 3.6)
        & (length > 0.30)
        & (length < 1.1)
    )

    # Exponential memory in accepted-window units. Numerically stable for long records.
    def accum(values, weights):
        r = np.empty_like(values)
        state = np.zeros(values.shape[1])
        decay = np.exp(-weights / 13.0)
        for z in range(len(weights)):
            if weights[z] > 0:
                state *= decay[z]
                state += values[z] * weights[z]
            r[z] = state
        return r.T

    one = np.ones(len(k))
    weight, logratio, velocity = accum(
        np.column_stack((one, np.log(np.clip(ratio, 0.65, 1.55)), speed)), w
    )
    # Shrink toward no personal scaling and a broad walking-speed prior.
    factor = np.exp(logratio / (weight + 2.0)).clip(0.70, 1.45)
    typical = (velocity + 1.25) / (weight + 1.0)
    quality = weight / (weight + 2.0)
    # Ridge regression of metres per detected contact on contacts per second.
    x = c - 1.8
    mass, sx, sxx, sy, sxy = accum(np.column_stack((one, x, x * x, length, x * length)), ws)
    a00 = mass + 1.5
    a11 = sxx + 1.35
    b0 = sy + 0.69 * 1.5
    b1 = sxy + 0.18 * 1.35
    det = a00 * a11 - sx * sx
    intercept = np.where(mass > 0, ((b0 * a11 - b1 * sx) / det).clip(0.44, 0.95), 0.69)
    slope = np.where(mass > 0, ((b1 * a00 - b0 * sx) / det).clip(0.02, 0.36), 0.18)
    qstep = mass / (mass + 1.5)
    # Forward fill after each receipt. Never interpolate to an earlier position.
    idx = np.searchsorted(k, np.arange(n), side="right")
    return tuple(
        np.r_[default, v][idx]
        for default, v in [
            (1.0, factor),
            (1.25, typical),
            (0.69, intercept),
            (0.18, slope),
            (0.0, quality),
            (0.0, qstep),
        ]
    )


def adapt(raw, obs, steps=None, *, learn=True):
    """Adapt within a walk. Inputs are causal at a fixed 2 Hz, origin at row 0.

    raw : complex metres, cumulative horizontal inertial position
    obs : index, z (complex metres), acc (metres) in order of receipt
    steps : interval step counts or NaN; None disables the pedometer channel
    learn=False is the same generic pace estimator without any personal fit.
    """
    u, k, g, a, s, have = _inputs(raw, obs, steps)
    n = len(u)
    d = np.minimum(np.abs(np.diff(u, prepend=u[0])), 1.5)
    scale, personal_speed, b0, b1, certainty, calibration = _learn(
        u, k if learn else k[:0], g, a, s, have, d
    )
    # Use 4 s of observations; the newest 1.5 s guard stops and starts.
    active = d > 0.065
    recent = _sum(s, 3)
    stopped = (~active) & ((recent == 0.0) | (_sum(active, 2) == 0.0))
    k0 = np.arange(n)
    lower = np.maximum(np.maximum.accumulate(np.where(stopped, k0 + 1, 0)), k0 - 7)

    def in_bout(x):
        y = np.r_[0.0, np.cumsum(x, dtype=float)]
        return y[1:] - y[lower]

    support = in_bout(have)
    cadence = (2.0 * in_bout(s) / np.maximum(support, 1.0)).clip(0.0, 3.8)
    stride = (b0 + b1 * (cadence - 1.8)).clip(0.33, 1.1)
    stride = np.where(cadence > 0, stride, b0)
    instant = 2.0 * d * scale
    smoothed = 2.0 * scale * _sum(d, 3) / np.maximum(1.0, _sum(active, 3))
    inertial = 0.7 * instant + 0.3 * smoothed
    # Slow drift in steady motion can use the user's learned mean speed, but
    # stop/run evidence makes a walking-speed prior unreliable.
    similar = np.clip(1.0 - np.abs(inertial - personal_speed) / 0.75, 0.0, 1.0)
    inertial += 0.16 * certainty * similar * (personal_speed - inertial)
    observed = (_sum(have, 3) >= 2.0) & (recent > 0.0)
    confidence = np.clip((support - 1.0) / 6.0, 0.0, 1.0) * observed
    weight = (0.45 + 0.38 * calibration) * confidence
    # A single accelerometer glitch does not imply continued walking. Missing
    # pedometer data falls back to inertial motion, including moving facilities.
    speed = (1.0 - weight) * inertial + weight * (cadence * stride)
    speed = np.where(stopped, 0.0, np.clip(speed, 0.0, 3.0))
    trust = 1.0 - (1.0 - weight) * (1.0 - 0.65 * certainty)
    trust = np.where(stopped, 0.0, trust)
    return dict(
        speed=speed,
        stride=stride,
        trust=trust,
        cadence=cadence,
        scale=scale,
        mean_speed=personal_speed,
        scale_trust=certainty,
        stride_trust=calibration,
    )


def unit(v):
    return v / np.maximum(0.001, abs(v))


def diff(a):
    return np.diff(a, prepend=a[0])


def frame(st, b, y, aim):
    n = len(b)
    j = np.arange(n)
    ids = b[:, 9].astype(int)
    g = st.g
    z = g["xy"][ids]
    f = g["floor"][ids]
    d = b[:, 0] + 1j * b[:, 1]
    u = np.cumsum(d)
    raw = b[:, 17] + 1j * b[:, 18]
    # The prior's registered vertical exit is the origin of the new floor.
    landing = np.maximum.accumulate(np.where(b[:, 12] > 0, j, 0))
    prev = lambda w: np.maximum(landing, j - w)
    vec = u - u[prev(6)]
    fast = u - u[prev(2)]
    bend = (abs(fast) > 0.36) & ((unit(vec) * unit(fast).conj()).real < 0.60)
    vec = np.where(bend, fast, vec)
    last = np.maximum.accumulate(np.where(abs(vec) > 0.23, j, 0))
    ax = unit(vec[last])
    ax = np.where((abs(ax) < 0.5) | (last < landing), 1.0 + 0j, ax)
    ids9 = y[:, 0]
    display = np.where(f == g["floor"][ids9], g["xy"][ids9], z)
    return SimpleNamespace(
        n=n,
        j=j,
        ids=ids,
        floor=f,
        d=d,
        imu=u,
        raw=raw,
        ax=ax,
        landing=landing,
        prev=prev,
        z=z,
        display=display,
        aim=aim,
        odometer=np.cumsum(abs(d)),
        prior=b[:, 2] + 1j * b[:, 3],
        height=b[:, 19],
        gate=b[:, 11] >= 0,
        same=g["floor"][ids9] == f,
    )


def relative(m, obs):
    # Only GPS differences enter this branch. No zero-time fix is manufactured.
    i = np.asarray(obs["index"], int)
    z = obs["z"]
    a = obs["acc"]
    empty = np.zeros(m.n)
    if not len(i):
        return [np.full(m.n, 180.0)] + [empty] * 24
    p = np.searchsorted(i, m.j, side="right") - 1
    t = np.maximum(p, 0)
    age = m.j - i[t]
    ax = m.ax.conj()
    arr = [np.where(p >= 0, age, 180.0).clip(0, 180)]
    for window in (2, 16, 38, 78):
        u = np.searchsorted(i, i - window, side="right") - 1
        ok = (p >= 0) & (u[t] >= 0)
        l = np.maximum(0, u[t])
        start = i[l]
        end = i[t]
        dt = (end - start) / 2.0
        obs_delta = z[t] - z[l]
        imu = m.imu[end] - m.imu[start]
        screen = m.display[end] - m.display[start]
        radius = np.hypot(a[t], a[l])
        progress = (obs_delta * ax).real
        err = (obs_delta - screen) * ax
        direction = (unit(obs_delta) * unit(imu).conj()).real
        ok &= (
            (start >= m.landing)
            & (abs(obs_delta) > 0.15)
            & (abs(obs_delta) < 3.0 * dt + 3.0)
            & (dt <= 52)
            & (age <= 24)
        )
        confidence = np.exp(-np.maximum(0, age) / 16.0) * abs(imu) / (abs(imu) + 0.45 * radius + 0.1)
        confidence *= np.clip(0.35 + 0.65 * direction, 0.0, 1.0) / (
            1.0 + abs(obs_delta - imu) / (0.5 * radius + 1.0)
        )
        arr.extend(
            np.where(ok, v, 0.0)
            for v in (
                confidence,
                progress / np.maximum(1.0, dt),
                err.real * confidence,
                abs(err.imag) * confidence,
                ((obs_delta - imu) * ax).real * confidence,
                direction,
            )
        )
    return arr


def path_state(m):
    # Signed progress along the sequence of local corridor directions between
    # turns. Keep direction continuous through rests; reject a lateral zigzag.
    j = m.j
    ax = m.ax
    motion = m.display - m.display[m.prev(10)]
    aligned = ((unit(motion) * ax.conj()).real > 0.82) & (abs(motion) > 1.0)
    heading = unit(ax + np.where(aligned, 0.45 * unit(motion), 0j))
    turn = (heading * heading[m.prev(5)].conj()).real < 0.55
    reset = turn | m.gate | (j == m.landing)
    start = np.maximum.accumulate(np.where(reset, j, 0))
    along = (diff(m.display) * heading.conj()).real
    abs(m.d)
    delta = (m.d * heading.conj()).real
    # Per-segment odometry, surface arc and forward distance credited by the display.
    credited = np.cumsum(along)
    walked = np.cumsum(np.clip(delta, 0.0, None))
    side = np.cumsum(abs((diff(m.display) * heading.conj()).imag))
    odom = m.odometer
    past = m.prior - m.display
    terms = [
        np.minimum(j - start, 180),
        aligned,
        abs(motion),
        turn,
        (past * heading.conj()).real,
        abs((past * heading.conj()).imag),
        abs(m.height - m.height[m.prev(7)]),
        m.gate,
        m.same,
    ]
    for a in [start, m.prev(6), m.prev(18), m.prev(42), m.prev(86)]:
        inst = m.imu - m.imu[a]
        span = m.display - m.display[a]
        prog = credited - credited[a]
        L = walked - walked[a]
        terms.extend(
            (
                prog,
                L,
                L - prog,
                side - side[a],
                odom - odom[a] - L,
                ((inst - span) * heading.conj()).real,
                abs(inst) / (odom - odom[a] + 0.01),
                abs(span) - prog,
            )
        )
    m.segment = start
    m.heading = heading
    m.shown = credited - credited[start]
    m.travel = walked - walked[start]
    return terms


def personal(m, obs, steps, learn):
    r = adapt(m.raw, obs, steps, learn=learn)
    move = 0.5 * r["speed"]
    cumulative = np.cumsum(move)
    delta = np.cumsum(move * unit(m.d))
    terms = [
        r[k]
        for k in (
            "speed",
            "stride",
            "cadence",
            "scale",
            "mean_speed",
            "trust",
            "scale_trust",
            "stride_trust",
        )
    ]
    for w in (6, 20, 48, 98):
        a = m.prev(w)
        speed = cumulative - cumulative[a]
        terms.extend(
            (
                speed,
                speed - (m.odometer - m.odometer[a]),
                ((delta - delta[a] - m.display + m.display[a]) * m.ax.conj()).real,
            )
        )
    return terms


def make(st, b, y, aim, obs, steps, reach, extras=True):
    m = frame(st, b, y, aim)
    q = (m.aim - m.display) * m.ax.conj()
    columns = {"common": [abs(m.d), q.real, abs(q.imag), np.minimum(60, m.j - m.landing)]}
    columns["D"] = path_state(m)
    columns["G"] = relative(m, obs)
    columns["P"] = personal(m, obs, steps, True)
    if extras:
        columns["N"] = personal(m, obs, None, True)
        columns["F"] = personal(m, obs, steps, False)
    m.region = r = reach.region(b, m)
    loc = r["local"]
    glob = r["global_d"]
    span = r["walked"]
    columns["A"] = [
        r["local_cap"] - loc,
        r["global_cap"] - glob,
        m.odometer - glob,
        span - loc,
        span,
        abs(m.z - m.z[m.landing]) - loc,
        abs(m.z - m.z[0]) - glob,
        (m.z - m.z[m.landing]).real * m.ax.real + (m.z - m.z[m.landing]).imag * m.ax.imag,
        abs(m.imu - m.imu[m.landing]) - loc,
    ]
    m.features = {
        k: np.column_stack(items).clip(-300.0, 300.0).astype("f") for k, items in columns.items()
    }
    if not all(np.isfinite(x).all() for x in m.features.values()):
        raise ValueError("bad feature")
    return m


class Reach:
    def __init__(self, st):
        self.st = st
        g = st.g
        self.z = g["xy"]
        self.floor = g["floor"]
        e = g["edges"]
        q = st.nodes
        cross = q[q[:, 2] == 1, 3:5]
        links = q[q[:, 2] != 1, :2]

        def graph(x):
            src, dst = np.unique(x, axis=0).T
            # Lower bound on horizontal travel; standing vertical travel costs no horizontal metres.
            w = np.maximum(1e-6, abs(self.z[src] - self.z[dst]))
            return csr_matrix((w, (src, dst)), shape=(len(self.z),) * 2)

        edges = np.vstack([e, e[:, ::-1], cross])
        self.walk = graph(edges)
        self.all = graph(np.vstack([edges, links]))
        self.tree = lru_cache(maxsize=112)(self._tree)

    def _tree(self, origin, flat):
        return dijkstra(
            self.walk if flat else self.all, directed=True, indices=int(origin), return_predecessors=True
        )

    def nearest(self, target, f):
        r = np.empty(len(f), int)
        for level in np.unique(f):
            ix = np.flatnonzero(f == level)
            ids, tree = self.st.index[level]
            r[ix] = ids[tree.query(points(target[ix]))[1]]
        return r

    def region(self, b, m):
        # Sensor-only pressure and inertial start. An observed landing defines another
        # local anchor. Never restart at a nearby GPS point or a route instruction.
        v = m.ids
        origin = int(v[0])
        total, _ = self.tree(origin, False)
        trip = m.odometer
        at = m.landing
        walked = trip - trip[at]
        # Allow grid discretisation and noisy pace. More uncertainty after long trips.
        global_budget = np.minimum(1.5 * m.j, trip * 1.10 + 2.4 + 0.41 * np.sqrt(trip))
        local_budget = np.minimum(1.5 * (m.j - at), walked * 1.10 + 1.5 + 0.35 * np.sqrt(walked))
        blocks = []
        ends = np.r_[np.flatnonzero(np.diff(at)) + 1, len(v)]
        local = np.zeros(len(v))
        lower = total[v].copy()
        for a, h in zip(np.r_[0, ends[:-1]], ends):
            x = int(v[a])
            d, _ = self.tree(x, True)
            local[a:h] = d[v[a:h]]
            blocks.append((slice(a, h), x))
        return dict(
            blocks=blocks,
            origin=origin,
            local=local,
            global_d=lower,
            global_cap=global_budget,
            local_cap=local_budget,
            walked=walked,
        )

    def limit(self, m, proposal):
        # Clip a requested guide on the predecessor chain *before* the normal
        # physical display solver. The latter still has precedence for vertical rescue.
        region = m.region
        total, _ = self.tree(region["origin"], False)
        q = self.nearest(proposal, m.floor)
        changed = np.zeros(len(q), bool)
        for seg, key in region["blocks"]:
            d, prev = self.tree(key, True)
            k = q[seg].copy()
            glob = region["global_cap"][seg]
            loc = region["local_cap"][seg]
            # An inferred landing already requires at least total[key] of progress.
            # A conflict at that landing must not send the walker back to the old floor.
            valid = np.isfinite(total[key])
            glob = np.maximum(glob, total[key])
            disconnected = ~np.isfinite(d[k])
            k[disconnected] = key
            while True:
                bad = (k != key) & ((d[k] > loc + 0.0001) | ((total[k] > glob + 0.0001) & valid))
                if not bad.any():
                    break
                k[bad] = prev[k[bad]]
                if (k < 0).any():
                    raise ValueError("invalid predecessor")
            changed[seg] = k != q[seg]
            q[seg] = k
        return np.where(changed, self.z[q], proposal), changed


def design(m, k):
    feat = m.features[k]
    along = m.ax.conj()
    imu = abs(m.d)
    cadence = feat[:, 2]
    step = feat[:, 1] * cadence * 0.5
    w = feat[:, 5]
    move = np.where((imu > 0.02) & (cadence > 0), step, imu)
    pace = np.where(imu > 0.02, 0.5 * feat[:, 0], 0.0)
    adjusted = m.ax * np.where(cadence > 0, move, pace)
    # The live screen can lag the guide. Compare four distance measurements
    # to *achieved* progress over intervals starting on this same level.
    base = (m.aim - m.display) * along
    col = [
        base.real,
        abs(base.imag),
        abs(m.height - m.height[m.prev(6)]),
        m.gate,
        np.minimum(m.j - m.landing, 180),
        np.minimum(m.j - m.segment, 90),
        w,
        feat[:, 3],
        feat[:, 6],
        feat[:, 7],
    ]
    s = np.cumsum(np.column_stack((imu, pace, move, cadence > 0, unit(m.d) * pace, adjusted)), axis=0)
    for a in [m.prev(10), m.prev(28), m.prev(68), m.prev(138), m.landing]:
        dur = np.maximum(1.0, m.j - a)
        step_sum, hybr, ped, covered, vel, calc = (s - s[a]).T
        d = (m.display - m.display[a]) * along
        straight = (m.imu - m.imu[a]) * along
        raw = (m.raw - m.raw[a]) * along
        p = (m.prior - m.prior[a]) * along
        col.extend(
            [
                abs(straight) / (step_sum.real + 0.2),
                covered.real / dur,
                (hybr.real - step_sum.real) / dur,
                (ped.real - step_sum.real) / dur,
                ((vel * along) - d).real - base.real,
                ((calc * along) - d).real - base.real,
                (straight - d).real - base.real,
                (p - d).real - base.real,
                (raw - straight).real,
                abs((straight - d).imag),
                (calc * along - straight).real,
                (vel * along - straight).real,
            ]
        )
    for j in range(4):
        c = m.features["G"][:, 1 + 6 * j : 7 + 6 * j]
        col.extend([c[:, 0], c[:, 2], c[:, 4]])
    return np.column_stack(col).clip(-160.0, 160.0).astype("f")


class Pace:
    def __init__(self, lib, data):
        self.func = lib.forest
        self.rows, self.off = data["pace_rows"], data["pace_off"]
        self.intercept, self.dim = float(data["pace_b"]), int(data["pace_d"])

    def __call__(self, x):
        x = np.ascontiguousarray(x, dtype="f")
        assert x.shape[1] == self.dim
        pred = np.empty(len(x))
        self.func(
            len(x),
            self.dim,
            x.ctypes.data,
            len(self.off) - 1,
            self.off.ctypes.data,
            self.rows.ctypes.data,
            self.intercept,
            pred.ctypes.data,
        )
        return pred
