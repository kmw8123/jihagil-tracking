"""Estimate distance and path bearing independently of wireless reception."""
from collections import deque
import numpy as np

from outage import rotations
from uah_trial import calibration, development
from tracking.train import xy
from .inputs import sv
from . import HERE, stamps


def features(speed, turn, slow):
    # Integrate in the phone's gyro frame. Mounting orientation cancels
    # when comparing the lengths of the measured and estimated chords.
    v = min(speed, 1.5)
    return np.array([1., (v-.4)/.3, min(1., abs(turn)*2), (slow-.4)/.3,
                     max(0., .25-v)*4.]) * v


def data(i):
    a = development.load(i, development.ready())
    t, y = a['t'], a['reference']
    s = abs(calibration.load(i)['v'])
    turn = rotations.load(i, t)
    slow = .4
    rows = []
    for speed, yaw in zip(s, turn, strict=True):
        slow = .88*slow+.12*speed
        rows.append(features(speed, yaw, slow))
    frame = np.exp(1j*(np.cumsum(turn)-.5*turn))
    acc = np.cumsum(np.asarray(rows)*frame[:, None], axis=0)
    k = t.searchsorted(y[:, 0], side='right')
    delta = np.diff(np.vstack([np.zeros(acc.shape[1]), acc])[k], axis=0)
    e, n = xy(y, a['origin']).T
    target = abs(np.diff(e+1j*n))
    norm = abs(delta[:, 0])
    clean = ((np.diff(y[:, 3]) == 0) & (target >= 5.) & (np.diff(y[:, 0]) < 45.)
             & (norm >= .55*target) & (norm < 1.7*target))
    x = (delta[clean]*(delta[clean, :1].conj()/norm[clean, None])).real
    return x/target[clean, None]


def fit(x):
    if x.shape[1] != 5 or len(x) < 25 or not np.isfinite(x).all():
        raise ValueError('Insufficient survey')
    prior = np.array([1., 0., 0., 0., 0.])
    ridge = np.diag([3., 8., 8., 12., 8.])
    coef = prior.copy()
    for _ in range(10):
        w = 1./np.sqrt(1.+((x @ coef-1.)/.125)**2)
        xt = x.T*w
        coef = np.linalg.solve(xt @ x+ridge, xt.sum(1)+ridge @ prior)
    return coef


def train():
    rows = {i:data(i) for i in sv.ALL}
    folds = {}
    for omit in sv.ROUTES+(None,):
        x = np.vstack([rows[i] for i in sv.split(omit)[0]])
        item = dict(routes=[r for r in sv.ROUTES if r != omit], pairs=len(x), coef=fit(x).tolist())
        folds[str(omit)] = item
        print(omit, len(x), np.round(item['coef'], 3))
    sv.train.dump(HERE/'stride.json', dict(source=stamps('motion.py ../outage/rotations.py '
                  '../uah_trial/calibration.py'), folds=folds))


def coefficients(i):
    fold = i[0] if i in sv.ALL else None
    meta = sv.train.jsonfile(HERE/'stride.json')
    if meta['source'] != stamps(' '.join(meta['source'])):
        raise ValueError('Refit distance')
    return np.array(meta['folds'][str(fold)]['coef'])


def unit(z):
    return z/abs(z) if abs(z) > 1.e-9 else 0j


class Motion:
    """Angles are counter-clockwise in East+i*North, lengths in metres."""
    def __init__(self, angle, coef):
        self.angle = angle
        self.coef = coef
        self.slow = .4
        self.phase = 1.+0j
        self.h = deque(maxlen=20)
        self.q = deque(maxlen=48)
        self.arc = deque(maxlen=20)

    def tick(self, heading, velocity, turn, rise):
        if not all(np.isfinite(x) for x in (heading, velocity, turn, rise)) or not 0 <= rise <= 1:
            raise ValueError('Invalid sensor')
        speed = abs(heading)
        self.slow = .88*self.slow+.12*speed
        model = features(speed, turn, self.slow) @ self.coef
        distance = max(.6*speed, min(1.42*speed, model))
        half = np.exp(.5j*turn)
        u = self.phase*half
        self.phase = unit(u*half)
        step = speed*(1.-.58*rise)
        self.q.append(step*unit(velocity)*u.conjugate())
        self.h.append(step*(u*self.angle)**4)
        self.arc.append(step)
        q = unit(sum(self.q))
        h = sum(self.h)/max(.1, sum(self.arc))
        # Only align coherent runs, and preserve halfway angles at junctions.
        correction = -.5*abs(h)*np.angle(h*q**4)/4.
        bearing = q*u*np.exp(1j*correction)
        return step*bearing, distance*(1.-.58*rise)*bearing


if __name__ == '__main__':
    train()
