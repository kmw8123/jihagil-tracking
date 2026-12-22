"""Online scoring of current measurements before any of them enter the controller."""
from collections import deque
import math
import numpy as np

THRESHOLD = .50
HISTORY = 32
FEATURES = ('confidence', 'prior_dist', 'target_dist', 'prior_target', 'delta_previous',
            'delta_target', 'recent_speed', 'straightness', 'parallel', 'perpendicular',
            'last_residual', 'last_confidence', 'last_age', 'history', 'agree3',
            'agree5', 'support', 'prior_support', 'target_support', 'prior_motion_error',
            'target_motion_error', 'mean_residual', 'last_motion', 'observed_motion')


def finite(z):
    return math.isfinite(abs(z))


class Window:
    """Consume half-second ticks. Unaccepted observations are still sensor evidence."""
    def __init__(self):
        self.rows = deque(maxlen=HISTORY)
        self.floor = None

    def update(self, floor, step, prior, target, obs):
        if not finite(step):
            raise ValueError('Non-finite displacement')
        if not math.isfinite(floor) or floor != self.floor or not (finite(prior) and finite(target)):
            self.rows.clear()
            self.floor = floor
        if not math.isfinite(floor) or not (finite(prior) and finite(target)):
            return None
        x = complex(obs[1], obs[2])
        quality = float(obs[3])
        valid = obs[0] == floor and finite(x) and math.isfinite(quality) and quality > 0.
        u, arc = self.rows[-1][:2] if self.rows else (0j, 0.)
        u, arc = u + step, arc + abs(step)
        self.rows.append((u, arc, prior, target, (x,quality) if valid else None))
        if not valid:
            return None
        past = list(self.rows)[:-1]
        start = self.rows[-min(len(self.rows), 9)]
        net = u-start[0]
        along = net / max(.25, abs(net))
        delta = (x-prior)*along.conjugate()
        drift = abs(prior-start[2]-net)
        shift = abs(target-start[3]-net)
        prev, old = past[-1][2:4] if past else (prior-step, target-step)
        v = [quality, abs(prior-x), abs(target-x), abs(target-prior),
             abs(x-prev-step), abs(x-old-step), (arc-start[1])/max(.5,min(4.,len(past)*.5)),
             abs(net)/max(.25,arc-start[1]), delta.real, abs(delta.imag)]
        last = [25.,0.,20.]
        weights = near = close = support = left = right = mean = last_step = movement = 0.
        for age, (before, _, _, _, hit) in enumerate(reversed(past), 1):
            if hit is None:
                continue
            old, q = hit
            proposal = old + u - before
            d = abs(x-proposal)
            if not weights:
                last = [d, q, age*.5]
                last_step, movement = abs(u-before), abs(x-old)
            weight = math.exp(-age/12.) * (.2+q)
            weights += weight
            near += weight * (d <= 3.)
            close += weight * (d <= 5.)
            for_dist = lambda z: weight*math.exp(-.5*(abs(z-proposal)/3.)**2)
            support += for_dist(x)
            left += for_dist(prior)
            right += for_dist(target)
            mean += weight * min(25.,d)
        den = max(weights,1.e-9)
        return v + last + [weights,near/den,close/den,support/den,left/den,right/den,
                           drift,shift,mean/den,last_step,movement]


def build(level, active, prior, target, fix, extras):
    n = len(active)
    if not n or fix.shape != (n,4) or extras.ndim != 2 or len(extras) != n:
        raise ValueError('Unexpected sensor shape')
    window = Window()
    ok = np.zeros(n, bool)
    x = np.zeros((n,len(FEATURES)),float)
    for i, args in enumerate(zip(level,active,prior,target,fix,strict=True)):
        row = window.update(*args)
        if row is not None:
            x[i] = row
            ok[i] = True
    if not np.isfinite(x).all() or not np.isfinite(extras).all():
        raise ValueError('Invalid uncertainty signal')
    return np.round(np.column_stack((x,extras)),6).astype('f4'), ok


def decision(model, level, active, prior, target, fix, extras):
    x, use = build(level,active,prior,target,fix,extras)
    p = np.zeros(len(x))
    if use.any():
        p[use] = model.predict_proba(x[use])[:,1]
    if not np.isfinite(p).all() or np.any((p>1) | (p<0)):
        raise ValueError('Invalid risk')
    return p < THRESHOLD, use, p
