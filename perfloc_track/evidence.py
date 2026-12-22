"""Retain strong sustained barometric changes when the learned endpoint says flat."""
import numpy as np
from .arrival import MISSING


def combine(p, predicted):
    """Confirm multi-window evidence for a missed departure, without waiting for a turn."""
    if len(p) != len(predicted)+1:
        raise ValueError('Pressure length')
    output = predicted.copy()
    history = []
    candidate = votes = 0
    for i, (v, result) in enumerate(zip(p[1:], predicted, strict=True)):
        if result == MISSING or not np.isfinite(v):
            history.clear()
            candidate = votes = 0
            output[i] = MISSING
            continue
        history = (history + [v])[-49:]
        if len(history) < 9:
            continue
        # Previous 8/16/24 s. Exclude a recent reversal. The full excursion
        # must exceed 2 m, with at least 1 m over another interval.
        changes = [-8434.5*np.log(v/history[-1-lag]) for lag in (16, 32, 48)
                   if lag < len(history)]
        if len(changes) < 2:
            continue
        sign = int(np.sign(sum(changes)))
        recent = -8434.5*np.log(v/history[-9])
        agree = sum(sign*d >= 1. for d in changes) >= 2
        large = max(sign*d for d in changes) >= 2.
        sign = sign if agree and large and sign*recent >= -.5 else 0
        votes = (votes+1 if candidate == sign else 1) if sign else 0
        candidate = sign
        if votes >= 3 and result == 0:
            output[i] = sign
    return output
