"""DDP actor ranking and posterior motion choice for the two other folds."""

import numpy as np
from scipy.special import expit, softmax

from .candidates import Proposals, decide, limit, predict

K = 16


def base_array(b, z):
    n = len(b)
    j = np.arange(n)
    start = np.maximum.accumulate(np.where(b[:, 12] > 0, j, 0))
    received = np.maximum.accumulate(np.where(b[:, 15] > 0, j, 0))
    d = b[:, 0] + 1j * b[:, 1]
    integral = np.cumsum(d)
    hold = lambda k: np.maximum(start, j - k)
    v = integral - integral[hold(10)]
    seen = np.maximum.accumulate(np.where(abs(v) > 0.5, j, 0))
    unit = v[seen] / np.maximum(0.01, abs(v[seen]))
    u = b[:, 13] + 1j * b[:, 14]
    u = u.copy()
    u[0] = z[0]
    radio = u[received] + integral - integral[received] - z
    d1 = integral - integral[hold(40)]
    # Rotate both displacements into the same walking frame before subtraction.
    towards = unit * (((d1 - (z - z[hold(40)])) * unit.conj()).real)
    pace = abs(d).cumsum()
    short = integral - integral[hold(16)]
    progress = (short * unit.conj()).real
    dist = pace - pace[hold(16)]
    behind = dist - ((z - z[hold(16)]) * unit.conj()).real
    consistent = np.clip((progress - 0.6 * dist) / (0.3 * dist + 0.1), 0, 1)
    shortfall = unit * np.maximum(0.0, behind) * consistent
    return unit, radio, towards, shortfall, j - received, j - start


class ActorBank:
    def __init__(self, st):
        self.st = st
        self.maker = Proposals(st)

    def rollout(self, b):
        st = self.st
        a, x, d, z, f = self.maker.make(b)
        unit, radio, course, lag, age, stable = base_array(b, z)
        accept = (stable >= 3) & (age < 42)
        prior = b[:, 2] + 1j * b[:, 3] - z
        q = [
            d[:, 4] * 0.5,
            limit(course * 0.45 + lag * 0.25, 8.0),
            0.5 * d[:, 3],
            limit(lag, 6.0),
            limit(0.55 * d[:, 6] + 0.45 * d[:, 4], 8.0),
            limit(0.45 * course + 0.45 * d[:, 1], 9.0),
            np.where(accept, limit(prior * 0.55 + radio * 0.18, 8.0), 0.0),
        ]
        proposals = np.column_stack([d, *q])
        proposals[stable < 3] = 0.0
        ids = np.empty_like(proposals.real, dtype="i")
        ids[:, 0] = b[:, 9].astype(int)
        for k in range(1, K):
            ids[:, k] = st.project(b, (proposals[:, k], z, f), 1.0, True)[:, 0]
        return (a, x, d, z, f), proposals, ids

    def contexts(self, b, pack, q, ids):
        g = self.st.g
        shared, diff, original, z, f = pack
        unit, radio, course, lag, age, stable = base_array(b, z)
        pos = g["xy"][ids]
        delta = pos - z[:, None]
        j = np.arange(len(b))
        d = b[:, 0] + 1j * b[:, 1]
        cum = d.cumsum()
        orient = delta / np.maximum(0.1, abs(delta))
        col = []

        def align(t):
            return (t * unit[:, None].conj()).real

        def comp(t):
            return abs((t * unit[:, None].conj()).imag)

        col.extend(
            [
                abs(q),
                align(q),
                comp(q),
                abs(delta),
                align(delta),
                comp(delta),
                abs(delta - q),
                g["floor"][ids] != f[:, None],
                g["paid"][ids] != g["paid"][ids[:, 0]][:, None],
                g["zone"][ids] != g["zone"][ids[:, 0]][:, None],
            ]
        )
        av = delta.mean(1, keepdims=True)
        col.extend(
            [
                abs(av - delta),
                abs(
                    delta
                    - np.median(delta.real, axis=1)[:, None]
                    - 1j * np.median(delta.imag, axis=1)[:, None]
                ),
            ]
        )
        refs = [b[:, 2] + 1j * b[:, 3] - z, g["xy"][b[:, 4].astype(int)] - z, radio, course, lag]
        for t in refs:
            r = t[:, None]
            col.extend([(r * orient.conj()).real, abs(r) - abs(r - delta)])
        for h in (1, 6, 18, 48):
            i = np.maximum(0, j - np.minimum(stable, h))
            projected = pos - pos[i]
            prior = (cum - cum[i])[:, None]
            col.extend(
                [
                    abs(projected),
                    align(projected),
                    abs(projected - prior),
                    abs(z - z[i] - prior[:, 0])[:, None] - abs(projected - prior),
                ]
            )
        extra = np.stack(col, -1)
        shared = np.c_[
            shared,
            np.log1p(age),
            np.log1p(abs(course)),
            np.log1p(abs(lag)),
            np.log1p(abs(av[:, 0])),
            np.log1p(abs(delta).mean(1)),
        ]
        extra = np.sign(extra) * np.log1p(abs(extra))
        active = (abs(delta) > 0.40) & (g["floor"][ids] == f[:, None]) & (stable[:, None] > 1)
        active[:, 0] = True
        return shared.astype("f"), extra.astype("f"), active


def inputs(d, i, k):
    return np.column_stack([d["common"][i], d["local"][i, k], np.eye(K, dtype="f2")[k]])


def output(x, m):
    v = np.clip((x - m["avg"]) / m["sd"], -6.0, 6.0)
    a = np.maximum(0.0, v @ m["A"] + m["a"])
    b = np.maximum(0.0, a @ m["B"] + m["b"])
    t = b @ m["C"] + m["c"]
    p = np.column_stack(
        [
            softmax(t[:, :3], axis=1),
            softmax(t[:, 3:6], axis=1),
            expit(t[:, 6:9]),
            np.tanh(t[:, 9]),
            t[:, 10],
        ]
    )
    return p, (v, a, b)


def prediction(d, models):
    active = d["active"]
    out = np.zeros((*active.shape, 11), dtype="f")
    for start in range(0, len(active), 1024):
        i, k = np.nonzero(active[start : start + 1024])
        i += start
        x = inputs(d, i, k).astype("f")
        for m in models:
            out[i, k] += output(x, m)[0] * (1.0 / len(models))
    return out


def score_actions(d, p, rule):
    cost = rule["cost"]
    tau = rule["tau"]
    listw = rule["list"]
    relative = lambda q: q - q[:, 0:1]
    gain = 0.58 * (p[:, :, 3] - cost * p[:, :, 4]) + 0.42 * relative(p[:, :, 6])
    gain += 0.20 * relative(p[:, :, 7]) - 0.10 * relative(p[:, :, 8])
    gain += 0.10 * (p[:, :, 0] - cost * p[:, :, 1]) + 0.10 * p[:, :, 9]
    gain += listw * np.tanh(relative(p[:, :, 10]) * 0.5)
    gain[:, 0] = 0.0
    gain[~d["active"]] = 0.0
    old = np.vstack([gain[:1], gain[:-1]])
    old2 = np.vstack([old[:1], old[:-1]])
    # Past-only smoothing, restarted at a floor change or a new trajectory.
    ticks = np.arange(len(p))
    starts = np.cumsum(np.r_[0, d["size"][:-1]])
    reset = d["b"][:, 12].astype(bool).copy()
    reset[starts] = True
    age = ticks - np.maximum.accumulate(np.where(reset, ticks, 0))
    memory = rule["memory"]
    filtered = (1.0 - memory) * gain + memory * (0.70 * old + 0.30 * old2)
    continuous = d["active"] & np.roll(d["active"], 1, axis=0) & np.roll(d["active"], 2, axis=0)
    continuous[age < 2] = False
    filtered[~continuous] = gain[~continuous]
    filtered[~d["active"]] = -10000.0
    filtered[:, 0] = -10000.0
    ix = filtered.argmax(1)
    top = filtered[ticks, ix]
    action = np.where(top > tau, ix, 0)
    return action, top


def project(st, d, p, rule):
    g = st.g
    n = len(p)
    j = np.arange(n)
    a, confidence = score_actions(d, p, rule)
    ids = d["ids"][:, 0]
    offset = (g["xy"][d["ids"][j, a]] - g["xy"][ids]) * rule["mix"]
    if rule.get("retain", 0.0) > 0.0:
        # Low-margin decisions defer to the fixed causal selector on the same floor.
        agree = g["floor"][d["base"]] == g["floor"][ids]
        reserve = g["xy"][d["base"]] - g["xy"][ids]
        blend = rule["retain"] * np.clip(
            1.0 - np.maximum(confidence - rule["tau"], 0.0) * 1.85, 0.12, 1.0
        )
        offset = np.where(agree, offset + (reserve - offset) * blend, offset)
    ctr = 0
    out = []
    for size in d["size"]:
        sl = slice(ctr, ctr + size)
        out.append(
            st.project(d["b"][sl], (offset[sl], g["xy"][ids[sl]], g["floor"][ids[sl]]), 1.0, True)
        )
        ctr += size
    return np.vstack(out), a, confidence


AXIS = np.array([-32, -17, -12, -8, -5, -3, -1.5, 0, 1.5, 3, 5, 7.5, 10, 14, 19, 26, 40], "f")

CROSS = np.array([-25, -14, -8, -5, -3, -1.5, 0, 1.5, 3, 5, 8, 14, 25], "f")

CENTERS = (AXIS[:, None] + 1j * CROSS[None, :]).ravel()


def context(g, b):
    n = len(b)
    j = np.arange(n)
    anchor = np.maximum.accumulate(np.where(b[:, 12] > 0, j, 0))
    prev = lambda h: np.maximum(anchor, j - h)
    recv = np.maximum.accumulate(np.where(b[:, 15] > 0, j, 0))
    gate = np.maximum.accumulate(np.where(b[:, 11] >= 0, j, 0))
    ids = b[:, 9].astype(int)
    z = g["xy"][ids]
    f = g["floor"][ids]
    d = b[:, 0] + 1j * b[:, 1]
    u = np.cumsum(d)
    length = np.cumsum(abs(d))
    raw = b[:, 17] + 1j * b[:, 18]
    direction = u - u[prev(9)]
    last = np.maximum.accumulate(np.where(abs(direction) > 0.65, j, 0))
    heading = direction[last]
    forward = np.where(abs(heading) > 0.01, heading / np.maximum(0.01, abs(heading)), 1 + 0j)
    cloud = b[:, 4].astype(int)
    gi = b[:, 5].astype(int)
    radio = b[:, 13] + 1j * b[:, 14]
    radio[0] = z[0]
    displacement = radio[recv] + (u - u[recv]) - z
    reference = b[:, 2] + 1j * b[:, 3]
    cols = []
    mirror = []

    def scalar(*fields):
        cols.extend(fields)
        mirror.extend([1] * len(fields))

    def vector(*fields):
        for item in fields:
            v = item * forward.conj()
            cols.extend([v.real, v.imag])
            mirror.extend([1, -1])

    scalar(
        np.minimum(160, j - anchor),
        np.minimum(160, j - gate),
        j - recv,
        recv != 0,
        b[recv, 15],
        b[recv, 16],
        b[:, 12],
        b[:, 11] >= 0,
        g["paid"][ids],
        g["floor"][cloud] == f,
        g["floor"][gi] == f,
        abs(b[:, 19] - b[prev(10), 19]),
        abs(b[:, 19] - b[prev(32), 19]),
        abs(d),
        abs(direction),
        j - last,
    )
    vector(
        d,
        displacement,
        reference - z,
        np.where(f == g["floor"][cloud], g["xy"][cloud] - z, 0j),
        np.where(f == g["floor"][gi], g["xy"][gi] - z, 0j),
    )
    for h in [3, 9, 20, 40, 75, 130]:
        i = prev(h)
        drift = u - u[i]
        walk = z - z[i]
        length_h = length - length[i]
        scalar(
            length_h,
            abs(drift),
            abs(walk),
            abs(drift) / (length_h + 0.01),
            length_h - abs(walk),
            length_h - abs(drift),
            g["paid"][ids[i]] != g["paid"][ids],
        )
        vector(
            drift,
            walk,
            drift - walk,
            raw - raw[i] - drift,
            reference - reference[i] - drift,
            radio[recv] - radio[recv[i]] - u[recv] + u[recv[i]],
        )
    a = np.column_stack(cols).astype("f")
    a = np.sign(a) * np.log1p(abs(a))
    return a, np.array(mirror, "f"), forward, z, f


def logits(x, m):
    # NumPy representation of the frozen temporal model. No future padding.
    a = np.maximum(0.0, x @ m["A"] + m["a"])
    for i, h in enumerate(m["dilation"]):
        k = m["w" + str(i)]
        v = a @ k[2] + m["c" + str(i)]
        v[h:] += a[:-h] @ k[1]
        v[2 * h :] += a[: -2 * h] @ k[0]
        a = np.maximum(0.0, a + v)
    return a @ m["B"] + m["b"]


def posterior(x, m):
    v = np.clip((x - m["mean"]) / m["scale"], -6.0, 6.0)
    return softmax(logits(v, m), axis=1)


ALT = np.array(
    [
        complex(x, y)
        for x in [-9, -6, -4, -2, 0, 2, 4, 6, 8, 11, 14, 18]
        for y in [0, -2, 2, -4, 4, -7, 7]
        if x * x + y * y > 0 and x * x + y * y <= 18**2
    ],
    "F",
)


def payoffs():
    old = abs(CENTERS)[:, None]
    new = abs(CENTERS[:, None] - ALT[None, :])

    # Soft edges limit tipping by coarse 1.5m bins near thresholds.
    def within(r, a):
        return np.clip(0.5 + (r - a) * 0.62, 0.0, 1.0)

    hit = within(5.0, new)
    baseline = within(5.0, old)
    gain = hit - baseline
    better = np.clip((old - new - 0.5) / 1.0, 0, 1)
    worse = np.clip((new - old - 0.5) / 1.0, 0, 1)
    lost = np.maximum(0.0, -gain)
    reward = gain + 0.24 * (within(3.0, new) - within(3.0, old))
    reward += 0.10 * better + 0.027 * np.clip(old - new, -10.0, 10.0)
    risk = 0.45 * lost + 0.15 * worse
    return reward, risk


REWARD, RISK = payoffs()


def decision(p, rule):
    utility = p @ (REWARD - rule["cost"] * RISK)
    maxlen = rule["radius"]
    utility[:, abs(ALT) > maxlen] = -100.0
    pick = utility.argmax(1)
    return ALT[pick], utility[np.arange(len(p)), pick]


def guide(b, forward, action, confidence, rule):
    shift = forward * action
    j = np.arange(len(b))
    prev = np.maximum(j - 1, 0)
    # Filter in map axes. Cancel stale evidence at turns or floor changes.
    admitted = np.clip((confidence - rule["threshold"]) / rule["width"], 0.0, 1.0)
    if rule["hold"]:
        ok = (b[:, 12] == 0) & ((forward * forward[prev].conj()).real > 0.68)
        v = admitted * shift
        amt = np.where(ok, rule["hold"], 0.0)
        shift = v * (1.0 - amt) + amt * v[prev]
    else:
        shift = admitted * shift
    age = j - np.maximum.accumulate(np.where(b[:, 12] > 0, j, 0))
    shift[age < 3] = 0.0
    return shift * rule["strength"]


def choose(m, b, z, f, base, forward, p, rule, intent=None):
    a, conf = decision(p, rule)
    shift = guide(b, forward, a, conf, rule)
    if rule.get("incumbent", 0.0):
        # Defer to yesterday's selector when a proposed move offers little versus that position.
        reserve = np.where(m.g["floor"][base] == f, m.g["xy"][base] - z, 0j)
        local = (reserve * forward.conj()).astype("F")
        closest = abs(local[:, None] - ALT).argmin(1)
        old = np.sum(p * (REWARD - rule["cost"] * RISK).T[closest], axis=1)
        old = np.where(abs(local) < 1.0, 0.0, old)
        margin = conf - rule["incumbent"] * old
        new = guide(b, forward, a, np.ones(len(a)), rule)
        blend = np.clip((margin - rule["threshold"]) / rule["width"], 0.0, 1.0)
        blend[abs(a) < rule.get("minimum", 0.0)] = 0.0
        if intent is not None:
            reserve = intent
        shift = reserve + (new - reserve) * blend
    elif rule.get("keep", 0.0):
        match = m.g["floor"][base] == f
        reserve = m.g["xy"][base] - z
        protect = rule["keep"] * np.clip(1.0 - np.maximum(0.0, conf - rule["threshold"]) * 2.0, 0.0, 1.0)
        shift = np.where(match, shift + (reserve - shift) * protect, shift)
    out = m.project(b, (shift, z, f), 1.0, True)
    return out, abs(shift) > 0.24, conf


def vector(x, nets):
    return sum(posterior(x, m) for m in nets) / len(nets)


def advance(st, b, pack, base, intent, row, models):
    if row["kind"] == "fixed":
        return base, np.zeros(len(b), "i"), np.zeros(len(b))
    if row["kind"] == "density":
        x, _, axis, z, f = context(st.g, b)
        p = vector(x, models)
        return choose(st, b, z, f, base[:, 0], axis, p, row["rule"], intent)
    if row["kind"] != "rank":
        raise ValueError("unknown selector")
    bank = ActorBank(st)
    _, q, ids = bank.rollout(b)
    shared, extra, active = bank.contexts(b, pack, q, ids)
    d = dict(
        b=b,
        ids=ids,
        base=base[:, 0],
        size=np.array([len(b)]),
        common=shared.astype("f2"),
        local=extra.astype("f2"),
        active=active,
    )
    return project(st, d, prediction(d, models), row["rule"])


class Last:
    def __init__(self, m):
        self.m = m
        self.g = m.g
        self.response = m.response
        self.lib = m.lib
        self.course = m.course

    def project(self, b, est, gain, early):
        self.aim = est[0] + est[1]
        return self.m.project(b, est, gain, early)


def baseline(st, policy, b):
    v = policy
    pack = v.maker.make(b)
    intent, _ = decide(pack, predict(pack, v.weights), v.row["risk"], v.row["threshold"])
    old = st.project(b, (intent, pack[-2], pack[-1]), 1.0, True)
    proxy = Last(st)
    y, _, _ = advance(proxy, b, pack, old, intent, v.choice, v.models)
    return y, proxy.aim
