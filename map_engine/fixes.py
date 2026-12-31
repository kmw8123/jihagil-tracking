"""Causal Stage 3–6 horizontal signals. These two frozen-fix passes are distinct."""

import numpy as np
from scipy.signal import lfilter
from scipy.special import expit, softmax


def check(condition, message):
    if not condition:
        raise ValueError(message)


def points(z):
    return np.c_[z.real, z.imag]


GAINS = np.array([0.0, 0.025, 0.07, 0.15, 0.30, 0.55, 1.0])


def previous_features(t, raw, obs):
    i = obs["index"]
    a = obs["acc"]
    z = obs["z"]
    dt = np.diff(t[i], prepend=0.0)
    u = raw[i]
    error = z - u
    wander = abs(np.diff(error, prepend=0j))
    dk = abs(np.diff(u, prepend=raw[0]))

    def smooth(signal, k=0.22):
        return lfilter([k], [1.0, k - 1.0], signal) / lfilter([k], [1.0, k - 1.0], np.ones(len(signal)))

    bank = np.column_stack([lfilter([k], [1.0, k - 1.0], error) for k in GAINS])
    ar = np.maximum(a, 1.0)
    local = abs(error - bank[:, 3])
    F = np.c_[
        np.ones(len(i)),
        np.log(ar / 5.0),
        np.log1p(t[i] / 30),
        np.log1p(dt / 5),
        np.log1p(abs(error) / ar),
        np.log1p(local / ar),
        np.log1p(smooth(wander) / ar),
        np.log1p(wander / ar),
        np.log1p(abs(bank[:, 2] - bank[:, 5]) / ar),
        np.log1p(dk / np.maximum(1.0, dt)),
        np.log1p(smooth(dk) / 4),
        np.log1p(np.arange(1, len(i) + 1) / 10),
        np.log1p(local / 5.0),
        np.log1p(smooth(local) / 5),
    ]
    return F, bank


GAIN = np.array([0.0, 0.025, 0.07, 0.15, 0.30, 0.55, 1.0, 0.30, 0.55, 1.0, 0.15, 0.55])

N = len(GAIN)

DIM = 32


def features(t, raw, obs):
    i = obs["index"]
    if not len(i):
        return np.zeros((0, DIM)), np.zeros((0, N), complex)
    check(i[0] > 0 and np.all(np.diff(i) > 0) and i[-1] < len(t), "causal indices")
    base, bank = previous_features(t, raw, obs)
    pos = obs["z"]
    u = raw[i]
    delta = pos - u
    dz = np.diff(pos, prepend=raw[0])
    step = np.diff(u, prepend=raw[0])
    dt = np.diff(t[i], prepend=t[0])
    norm = np.log1p

    def avg(x, k=0.2):
        return lfilter([k], [1.0, k - 1.0], x) / lfilter([k], [1.0, k - 1.0], np.ones(len(x)))

    def dot(x, y):
        return (x * y.conj()).real

    def align(x, y):
        return dot(x, y) / (abs(x) * abs(y) + 0.5)

    moving = abs(dz) > 0.05
    last_move = np.maximum.accumulate(np.where(moving, t[i], 0.0))
    age = t[i] - last_move
    proj = np.clip(dot(step, dz) / (abs(step) ** 2 + 0.5), -3, 3)
    k = np.maximum(0, np.arange(len(i)) - 4)
    v = u - u[k]
    w = pos - pos[k]
    short = u - raw[np.maximum(0, i - 10)]
    long = u - raw[np.maximum(0, i - 28)]
    extra = np.c_[
        norm(abs(dz)),
        norm(abs(dz) / dt),
        norm(age),
        avg(~moving),
        align(step, dz),
        avg(align(step, dz)),
        proj,
        avg(proj),
        norm(abs(v)),
        norm(abs(w)),
        align(v, w),
        norm(abs(v - w)),
        norm(abs(short)),
        norm(abs(long)),
        align(short, delta - bank[:, 2]),
        norm(abs(delta - delta[0])),
        np.full(len(i), norm(abs(delta[0]))),
        norm(abs(pos - raw[0])),
    ]
    x = np.column_stack((base, extra))
    check(x.shape[1] == DIM and np.isfinite(x).all(), "invalid trust input")

    def ema(x, k):
        return lfilter([k], [1.0, k - 1.0], x)

    proposals = np.c_[
        bank,
        ema(delta + short, 0.30),
        ema(delta + long * 0.65, 0.55),
        delta + short,
        ema(delta - delta[0], 0.15),
        ema(delta - 0.5 * delta[0], 0.55),
    ]
    return x, proposals


def matrix(x, net):
    return np.clip((x - net["mean"]) / net["sd"], -5.0, 5.0)


def append(x):
    return np.column_stack((x, np.ones(len(x))))


def head(x, net):
    a = matrix(x, net)
    trust = expit(append(np.tanh(append(a) @ net["qa"])) @ net["qb"]).ravel()
    h = np.tanh(append(np.c_[a, (trust - 0.3) * 4]) @ net["a"])
    y = append(h) @ net["b"]
    fast = softmax(y[:, :N], axis=1)
    slow = softmax(y[:, N : 2 * N], axis=1)
    half = 0.5 + 59.5 * expit(y[:, -1])
    return trust, fast, slow, half


def diagnostics(t, raw, obs, net):
    x, m = features(t, raw, obs)
    trust, fast, slow, half = head(x, net)
    return dict(
        trust=trust,
        gain=fast @ GAIN,
        half_life_s=half,
        quick=(m * fast).sum(1),
        stable=(m * slow).sum(1),
    )


def predict(t, raw, obs, net):
    idx = obs["index"]
    if not len(idx):
        return raw.copy()
    d = diagnostics(t, raw, obs, net)
    k = np.searchsorted(idx, np.arange(len(t)), side="right") - 1
    use = k >= 0
    j = k[use]
    keep = np.exp2(-(t[use] - t[idx[j]]) / d["half_life_s"][j])
    path = raw.copy()
    path[use] += keep * d["quick"][j] + (1 - keep) * d["stable"][j]
    return path


def display(z):
    # Same recurrence as stage3_fixes.legacy.display, excluding its training imports.
    out = z.copy()
    for j in range(1, len(z)):
        d = z[j] - out[j - 1]
        out[j] = out[j - 1] + d * min(1.0, 1.5 / max(1e-10, abs(d)))
    return out


def hard(t, raw, obs):
    """Point-in-time outputs. moving/stale per tick and frozen/keep per fix.

    A fixed-coordinate observation during net progression is suspect; discard
    that update, not the underlying history or any later independent update.
    A long gap flags uncertainty even if the person is standing still.
    """
    t = np.asarray(t, float)
    raw = np.asarray(raw, complex)
    i = np.asarray(obs["index"])
    z = np.asarray(obs["z"], complex)
    if not (
        t.ndim == i.ndim == 1
        and t.size > 0
        and t.shape == raw.shape
        and i.shape == z.shape
        and np.all(np.diff(t) > 0)
        and all(np.isfinite(x).all() for x in (t, raw, z))
    ):
        raise ValueError("invalid or unordered samples")
    if i.size and (i.dtype.kind not in "iu" or i[0] <= 0 or i[-1] >= t.size or (i[1:] <= i[:-1]).any()):
        raise ValueError("fix indices must be strictly increasing after the start")
    i = i.astype(np.intp, copy=False)
    # Cumulative distance allows a turn or U-turn. Limit implausible bursts.
    steps = np.minimum(np.abs(np.diff(raw)), 3.0 * np.diff(t))
    path = np.r_[0.0, np.cumsum(steps)]
    left = t.searchsorted(t - 1.5, side="right") - 1
    left = np.maximum(left, 0)
    moving = path - path[left] > 0.32 * (t - t[left])
    frozen = np.zeros(i.size, bool)
    # An immediate revisit near the same spot after a loop is not stale.
    frozen[1:] = moving[i[1:]] & (np.abs(np.diff(z)) <= 0.12) & (np.abs(np.diff(raw[i])) >= 0.55)
    usable = i[~frozen]
    recent = np.zeros(t.size, dtype=np.intp)
    recent[usable] = usable
    np.maximum.accumulate(recent, out=recent)
    newest = np.zeros(t.size, dtype=np.intp)
    newest[i] = i
    np.maximum.accumulate(newest, out=newest)
    stale = (newest > recent) | (t - t[recent] > 10.0)
    return dict(moving=moving, frozen=frozen, keep=~frozen, stale=stale)


def motion_select(t, raw, obs):
    """Stage 4 compatible subset of OS fixes."""
    keep = hard(t, raw, obs)["keep"]
    return {k: np.asarray(v)[keep] for k, v in obs.items()}


def model():
    return np.array(
        [
            -9.721907505703022,
            7.732189339378192,
            0.2074267549968086,
            1.4941953335055722,
            7.582449240688473,
            -1.4555946772105748,
            -0.37844815987997743,
            -0.3593465926107007,
            -0.44708672555173035,
        ]
    ), 0.5


def soft_features(t, raw, obs):
    i = np.asarray(obs["index"], int)
    z = np.asarray(obs["z"])
    if len(i) < 2:
        return np.empty((0, 9))
    u = np.diff(raw[i])
    d = np.diff(z)
    v = abs(u)
    h = abs(d)
    x = np.r_[0.0, np.cumsum(abs(np.diff(raw)))]
    dt = np.diff(t[i])
    speed = np.diff(x[i]) / dt
    return np.c_[
        np.log(0.025 + h),
        np.log(0.1 + v),
        np.log(dt),
        np.log(0.1 + speed),
        np.log(0.05 + h / (v + 0.1)),
        v / (0.1 + np.diff(x[i])),
        (u * d.conj()).real / (v * h + 0.1),
        np.log1p(abs(d - u)),
        np.ones(len(d)),
    ]


def preliminary(t, raw, obs):
    h = hard(t, raw, obs)
    w, cut = model()
    i = obs["index"]
    if len(i) > 1:
        h["frozen"][1:] |= (expit(soft_features(t, raw, obs) @ w) >= cut) & h["moving"][i[1:]]
    h["keep"] = ~h["frozen"]
    return {k: h[k] for k in ["frozen", "keep", "moving"]}


def classify(t, raw, obs):
    x = preliminary(t, raw, obs)
    i = np.asarray(obs["index"], int)
    if len(i) > 1:
        x["frozen"][1:] &= abs(np.diff(np.asarray(raw)[i])) >= 0.55
        x["keep"] = ~x["frozen"]
    return x


def select(t, raw, obs):
    keep = classify(t, raw, obs)["keep"]
    return {k: v[keep] for k, v in obs.items()}
