"""Pressure-based landing detection and the second hypothesis near links."""

import numpy as np

from .fixes import display, points


def correct(t, raw, estimate, floors, height, links, levels, *, track=None):
    """At 2 Hz; outputs (sample, static row). Optional track is the prior beam."""
    n = len(t)
    assert (
        n
        and np.allclose(np.diff(t), 0.5)
        and len(raw) == len(estimate) == len(floors) == len(height) == n
    )
    links = np.asarray(links, float).reshape(-1, 8)
    levels = dict(levels)
    start = links[:, 0] + 1j * links[:, 1]
    end = links[:, 3] + 1j * links[:, 4]
    target = np.full(n, np.nan + 0j)
    events = []
    disp = estimate if track is None else track
    # Candidate crossings of the gate plane with prior approach and matching IMU.
    proposed = []
    for row in np.flatnonzero(links[:, 6] == 1):
        span = end[row] - start[row]
        if abs(span) < 0.2:
            continue
        u = span / abs(span)
        z = (disp - (start[row] + end[row]) * 0.5) * u.conjugate()
        candidates = (
            np.flatnonzero(
                (z.real[1:] >= 0)
                & (z.real[:-1] < 0)
                & (floors[1:] == links[row, 2])
                & (abs(z.imag[1:]) <= 2.6)
            )
            + 1
        )
        for j in candidates:
            lo = max(0, j - 9)
            if floors[lo] != floors[j]:
                continue
            k = lo + int(z.real[lo:j].argmin())
            if z.real[k] > -1.25 or z.real[j] > 2.1 or abs(z.imag[k]) > 3.0:
                continue
            motion = (raw[j] - raw[k]) * u.conjugate()
            if motion.real < 1.05 or motion.real < 0.75 * abs(motion.imag):
                continue
            if abs(z[j] - z[j - 1]) > 2.1:
                continue
            at = (start[row] + end[row]) * 0.5 + u * min(z.real[j], 0.85)
            proposed.append((int(j), abs(z.imag[j]) + 0.2 * abs(motion.imag), int(row), at))
    last = int(floors[0])
    entered = 0
    for j in range(1, n):
        new = int(floors[j])
        if new == last:
            if abs(height[j] - levels[last]) < 0.75:
                entered = j
            continue
        if abs(height[j] - levels[new]) > 0.75 or j < 3:
            continue
        if int(floors[j - 1]) != new or abs(height[j - 1] - levels[new]) > 1.0:
            continue
        a = max(0, entered - 2)
        if abs(height[j] - height[a]) < 1.7:
            continue
        choices = []
        for row in np.flatnonzero((links[:, 2] == last) & (links[:, 5] == new) & (links[:, 6] >= 2)):
            kind = int(links[row, 6])
            delta = end[row] - start[row]
            step = raw[j] - raw[a]
            dist = abs(delta)
            entry = abs(start[row] - disp[a])
            exit_err = min(abs(disp[j] - end[row]), abs(disp[a] + step - end[row]))
            if entry > 23.0:
                continue
            if kind == 3:
                if abs(step) > max(5.0, dist + 3.0):
                    continue
                cost = entry + 0.35 * exit_err + 0.7 * abs(step - delta)
            else:
                if dist < 1.0:
                    continue
                forward = (step * delta.conjugate()).real / dist
                if kind == 2 and (forward < 0.13 * dist or abs(step) < 0.22 * dist):
                    continue
                if kind == 4 and forward < -1.0:
                    continue
                if abs(step) > max(dist * 2.4, dist + 10.0):
                    continue
                if kind == 4 and abs(step) < 2.0:
                    if entry > 5.0:
                        continue
                    cost = entry + 2.0
                else:
                    cost = entry + 0.3 * exit_err + 0.64 * abs(step - delta)
            choices.append((cost, int(row)))
        if choices:
            cost, row = min(choices)
            conflict = any(c - cost < 2.0 and abs(end[h] - end[row]) > 5.0 for c, h in choices)
            if not conflict and cost < 30.0:
                proposed.append((j, cost, row, end[row]))
        last, entered = new, j
    gate = -20
    for j, cost, row, at in sorted(proposed):
        if np.isfinite(target[j]):
            continue
        if links[row, 6] == 1:
            if j - gate < 12:
                continue
            gate = j
        target[j] = at
        events.append((j, row))
    # Hold the bias between the landmark and IMU only until evidence gets old.
    # No correction ever changes a prior output.
    idx = np.maximum.accumulate(np.where(np.isfinite(target), np.arange(n), -1))
    have = idx >= 0
    k = idx[have]
    z = estimate.copy()
    relative = target[k] + raw[have] - raw[k]
    retention = np.exp2(-(t[have] - t[k]) / 26.0)
    z[have] += retention * (relative - estimate[have])
    return dict(z=z, events=events, target=target)


def evidence(raw, cloud, alt, level):
    # Sustained disagreement with the secondary estimate alone may just be OS lag.
    j = np.arange(len(raw))
    k = np.maximum(j - 16, 0)
    d = raw - raw[k]
    v = cloud - cloud[k]
    length = np.r_[0.0, np.cumsum(abs(np.diff(raw)))]
    distance = length - length[k]
    stationary = (abs(v) < 0.42 * abs(d)) & (abs(d) > 2.0)
    conflict = (abs(v - d) > np.maximum(3.0, 0.7 * distance)) & (distance > 2.0)
    level_ok = level[k] == level
    signal = ((stationary | conflict) & level_ok) & (abs(alt - cloud) > 16.0)
    past = np.maximum.accumulate(np.where(signal, j, -50))
    return ((j - past) <= 16) | (abs(alt - cloud) > 40.0)


def guarded(st, t, raw, p, level, a, cloud):
    f, h, _ = st.surface.floor(p, level)
    est = a[:, 2] + 1j * a[:, 3]
    alt = correct(t, raw, display(est), f, h, st.links, st.level)
    prior = display(alt["z"])
    desired = f[np.maximum.accumulate(np.where(a[:, 8] >= 0, np.arange(len(f)), 0))]
    guide = np.full(len(t), -1, np.int32)
    for fl, (ids, tree) in st.index.items():
        i = np.flatnonzero(desired == fl)
        if len(i):
            guide[i] = ids[tree.query(points(prior[i]))[1]]
    cloud = np.ascontiguousarray(cloud, np.int32)
    assert (
        cloud.shape == t.shape and cloud.min() >= 0 and cloud.max() < len(st.elev) and np.all(guide >= 0)
    )
    g = st.g
    z = g["xy"][cloud]
    F = g["floor"][cloud]
    use = evidence(raw, z, prior, F)
    vote = np.where(use | (F != desired), prior, z)
    data = np.ascontiguousarray(
        np.c_[points(vote), h, desired, a[:, 10:12], np.linalg.norm(a[:, :2], axis=1)], np.float64
    )
    out = np.empty((len(t), 5), np.int32)
    st.lib.follow(
        st.handle,
        len(t),
        data.ctypes.data,
        cloud.ctypes.data,
        guide.ctypes.data,
        st.island.ctypes.data,
        st.elev.ctypes.data,
        out.ctypes.data,
    )
    ids = out[:, 0]
    z = g["xy"][ids]
    floors = g["floor"][ids]
    vert = np.flatnonzero(out[:, 2] >= 0)
    assert np.array_equal(vert, np.flatnonzero(np.diff(floors) != 0) + 1)
    assert np.all(ids[vert - 1] == st.nodes[out[vert, 2], 0]) and np.all(
        ids[vert] == st.nodes[out[vert, 2], 1]
    )
    flat = np.flatnonzero(np.diff(floors) == 0) + 1
    assert np.all((g["zone"][ids[flat]] != g["zone"][ids[flat - 1]]) == (out[flat, 1] >= 0))
    ev = [(int(j), int(max(out[j, 1:3]))) for j in np.flatnonzero(out[:, 1:3].max(1) >= 0)]
    return z, floors, ev, out


def detect(t, raw, pressure, start_floor, levels):
    """Return (committed_floor, [(decision, departure, arrival, from_floor, to_floor)]).

    t in seconds, raw in complex horizontal metres, pressure in any consistent
    absolute units, levels a mapping of floor IDs to static heights in metres.
    Samples without usable pressure retain the previous committed floor.
    """
    t = np.asarray(t, dtype=float)
    raw = np.asarray(raw, dtype=complex)
    p = np.asarray(pressure, dtype=float)
    current = int(start_floor)
    if (
        t.ndim != 1
        or not len(t)
        or raw.shape != t.shape
        or p.shape != t.shape
        or not np.isfinite(t).all()
        or not np.allclose(np.diff(t), 0.5)
        or not np.isfinite(raw).all()
    ):
        raise ValueError("aligned 2Hz sensor streams required")
    keys = np.array(list(levels), dtype=int)
    heights = np.array([levels[k] for k in keys], dtype=float)
    if current not in levels or not np.isfinite(heights).all():
        raise ValueError("invalid floor map")
    floors = np.full(len(t), current, dtype=np.int32)
    events = []
    ok = np.isfinite(p) & (p > 0)
    if not ok.any() or len(levels) < 2:
        return floors, events
    first = int(np.argmax(ok))
    measured = np.full(len(t), np.nan)
    measured[ok] = levels[current] + 8434.5 * np.log(p[first] / p[ok])
    # Weak filtering preserves the deceleration at the end of a ride.
    h = measured.copy()
    h[1:] = np.where(ok[:-1], 0.75 * measured[1:] + 0.25 * measured[:-1], measured[1:])
    step = np.abs(np.diff(raw, prepend=raw[0]))
    bias = 0.0
    origin = float(levels[current])
    active = False
    last = first
    dep = first
    streak = 1
    for j in range(first + 1, len(t)):
        floors[j] = current
        if not ok[j]:
            streak = 0
            continue
        streak += 1
        height = h[j] - bias
        rise = height - origin
        if not active:
            # Adapt drift on the flat. Freeze the baseline during vertical motion.
            if abs(rise) < 0.82:
                bias += 0.11 * rise
                continue
            if streak < 3 or j - last < 2:
                continue
            active = True
            # Backtrack only over received observations, stopping near the
            # origin rather than including a level approach to a staircase.
            dep = j - 1
            while dep > max(last, j - 16, j - streak + 1) and abs(h[dep] - bias - origin) > 0.28:
                dep -= 1
            if step[dep] < 0.13:
                low = max(last, dep - 8)
                while dep > low and step[dep] < 0.13:
                    dep -= 1
        if abs(rise) < 0.46:
            active = False  # aborted or drift receded
            continue
        if abs(rise) < 1.9 or streak < 3 or j - dep < 3:
            continue
        ix = int(np.argmin(np.abs(heights - height)))
        target = int(keys[ix])
        if target == current:
            continue
        alt = heights[ix]
        residual = height - alt
        if abs(residual) > 1.23 or abs(h[j - 1] - bias - alt) > 1.45:
            continue
        # Ongoing rapid motion through an intermediate floor is not a landing.
        if (
            streak < 4
            or abs(h[j] - h[j - 3]) > 0.93
            or abs(h[j] - h[j - 2]) > 0.67
            or abs(h[j] - h[j - 1]) > 0.53
        ):
            continue
        # On a gradual ramp the nearest level is often already the next
        # floor. Require either a small residual or a genuine levelling off.
        if abs(residual) > 0.70 and abs(h[j] - h[j - 3]) > 0.46:
            continue
        # Use the best plateau candidate from the final second for a smoother;
        # the public floor changes only now.
        arrival = j
        resting = step[j - 2] < 0.13 and step[j - 1] < 0.13
        if resting and step[j] > 0.18:
            arrival = j - 1
        elif not resting and abs(h[j - 1] - bias - alt) < abs(residual) + 0.05:
            arrival = j - 1
        events.append((j, dep, arrival, current, target))
        origin = float(alt)
        bias = 0.5 * (h[j] + h[j - 1]) - origin
        current = target
        floors[j] = current
        last = j
        active = False
    return floors, events
