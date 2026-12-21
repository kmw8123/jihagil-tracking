"""Floor change from causal accelerometer/gyroscope features only."""
import json
from pathlib import Path
import numpy as np
from scipy.special import softmax


def load_weights(year="2022"):
    with (Path(__file__).parent / f"weights_{year}.json").open(encoding="utf8") as f:
        return json.load(f)


def smooth(x, n):
    c = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(x, axis=0)])
    j = np.arange(1, len(x) + 1)
    return (c[j] - c[np.maximum(0, j - n)]) / np.minimum(n, j)[:, None]


def features(obs):
    # tracking.motion.encode columns 86,87 contain pressure. Exclude both.
    u = np.asarray(obs["X"])[:, :86]
    if u.shape[1] != 86:
        raise ValueError("Expected 86 IMU features")
    rot = np.asarray(obs["turn"])
    u = np.column_stack((u, rot, abs(rot)))
    m = smooth(u, 8)
    sd = np.sqrt(np.maximum(0, smooth(u*u, 8) - m*m))
    return np.column_stack((m, sd, smooth(u, 16)))


def score(x, w):
    v = np.clip((x - w["mean"]) / w["scale"], -5, 5)
    for layer, (a, b) in enumerate(zip(w["coef"], w["bias"])):
        v = v @ np.asarray(a) + b
        if layer + 1 < len(w["bias"]):
            v = np.maximum(0., v)
    return softmax(v, axis=1)


def decode(prob, valid, start, levels, threshold, duration, gap):
    levels = np.unique(levels)
    idx = int(np.searchsorted(levels, start))
    if idx >= len(levels) or levels[idx] != start:
        raise ValueError("Starting level missing from map")
    seq = np.zeros(len(prob), dtype=levels.dtype)
    # Probabilities are ordered down, flat, up. Sustained activity is one event.
    p = smooth(prob, 5)
    direction = np.where(p[:, 2] >= p[:, 0], 1, -1)
    active = np.maximum(p[:, 0], p[:, 2]) >= threshold
    signal = np.where(active & valid, direction, 0)
    last = 0
    steps = quiet = anchor = 0
    for i, sign in enumerate(signal):
        if sign:
            if sign != last:
                steps, last, anchor = 0, sign, idx
            quiet = 0
            steps += 1
            jumps = int(steps / (2 * duration) + .50)
            idx = min(len(levels)-1, max(0, anchor + sign*jumps))
        else:
            quiet += 1
            if quiet > gap * 2:
                last = 0
        seq[i] = levels[idx]
    return seq


def infer(obs, start_level, levels, weights):
    if not len(obs["t"]):
        return np.array([], float)
    p = score(features(obs), weights)
    return decode(p, np.asarray(obs["valid"]), start_level, levels, **weights["decision"])
