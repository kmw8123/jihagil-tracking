"""Predict the adjacent correction to a frozen floor tracker at 2 Hz."""
import numpy as np
from floors.model import smooth
from floorflow.v3 import model, teacher_prob
from signal_match.tree import infer

# An admission rule is picked only on training routes not used to fit that fold.
GRID = [(p, n) for p in (.4, .5, .6, .7) for n in (2, 4, 6)]
KEYS = ('motion', 'combined')


def evidence(o, floor, signals):
    """All windows end at the present tick. No pressure or absolute position."""
    n = len(floor)
    if not n or signals.shape[0] != n or len(o['X']) != n:
        raise ValueError('Inconsistent series')
    valid = np.asarray(o['valid'], bool) & np.isfinite(floor)
    q = np.where(valid, floor, -1)
    reset = np.r_[True, np.diff(q) != 0]
    t = np.arange(n)
    age = np.minimum(60, t - np.maximum.accumulate(np.where(reset, t, 0)))
    # Frozen, pressure-free decoder at 8ecf5f6, before the duration constraint.
    p = smooth(.8 * model.linear_prob(o) + .2 * teacher_prob(o), 5)
    p = np.where(valid[:, None], p, 0.)
    turn = np.where(valid, o['turn'], 0.)
    base = [q, age, valid, p]
    obs = np.c_[p, p >= .55, turn, abs(turn), valid]
    for k in (4, 12, 24, 36, 60):
        base.append(smooth(obs, k))
    inertial = np.column_stack(base)
    # Present and six-second anonymous signal summaries plus magnetic features.
    data = np.column_stack((inertial, signals))
    if not np.isfinite(data).all():
        raise ValueError('Nonfinite evidence')
    return dict(motion=inertial, combined=data), p, valid


def predict(x, w):
    return infer(w, x[:, w['columns']])


def admissible(level, p, valid, prob):
    """Only adjacent floors with recent concordant vertical motion can compete."""
    n = len(level)
    if (p.shape != (n,3) or prob.shape != (n,3) or valid.shape != (n,)
            or not np.isfinite(prob).all() or (prob < 0).any()
            or not np.allclose(prob.sum(1), 1.) or not np.isfinite(p).all()):
        raise ValueError('Invalid evidence')
    # Five seconds of strong activity within the last 16 seconds.
    evidence = smooth((p >= .55) & valid[:, None], 32)
    count = evidence * np.minimum(np.arange(1, n+1), 32)[:, None]
    move = prob.argmax(1) - 1
    ok = valid & (move != 0) & (level + move >= 0) & (level + move <= 2)
    ok &= count[np.arange(n), move + 1] >= 10
    return np.where(ok, move, 0), prob.max(1)


def apply(level, candidate, valid, policy):
    """Short-lived override, cleared upon baseline change, loss or timeout."""
    out = level.copy()
    signal, score = candidate
    threshold, duration = policy
    if duration < 1 or not 0 <= threshold <= 1 or len(signal) != len(out):
        raise ValueError('Invalid admission rule')
    active = age = streak = last = 0
    for i, s in enumerate(signal):
        if not valid[i] or i == 0 or level[i] != level[i-1]:
            active = age = streak = last = 0
            continue
        age += 1
        if score[i] < threshold or not s or abs(s) != 1 or age < 10:
            streak = last = 0
        else:
            streak = streak + 1 if s == last else 1
            last = s
            if streak >= duration and (not active or active == s):
                active = s
                expiry = i + 24
        if active and i > expiry:
            active = age = streak = last = 0
        if active:
            out[i] = level[i] + active
    return out
