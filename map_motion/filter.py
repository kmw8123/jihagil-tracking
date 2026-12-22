"""Online probability transport in a floor-aligned local metric frame."""
from math import ceil, isfinite
import cv2
import numpy as np
from route_transfer.online import cap, dot
from .surface import SIDE
from .motion import Motion

AXIS = np.arange(SIDE, dtype='f')


def window(z, radius):
    x, y = round(z.real), round(z.imag)
    return (slice(max(0, y-radius), max(0, y+radius+1)),
            slice(max(0, x-radius), max(0, x+radius+1)))


def paint(field, z, scale, weight):
    # Separable Gaussian kernel with continuous centre.
    iy, ix = window(z, ceil(scale*3.5))
    x = np.exp((-0.5/scale**2)*(AXIS[ix]-z.real)**2)
    y = np.exp((-0.5/scale**2)*(AXIS[iy]-z.imag)**2)
    field[iy, ix] += weight*y[:, None]*x


def centre(p, peak):
    iy, ix = window(peak, 6)
    q = p[iy, ix]
    x = AXIS[ix]
    y = AXIS[iy]
    w = np.exp(-.5/10.*((x-peak.real)**2+(y[:, None]-peak.imag)**2))*q
    return complex(w.sum(0) @ x, w.sum(1) @ y)/max(1.e-20, float(w.sum()))


def shift(p, step):
    x, y = step.real, step.imag
    if max(abs(x),abs(y)) > 1.:
        transform = np.float32([[1, 0, x], [0, 1, y]])
        return cv2.warpAffine(p, transform, (SIDE, SIDE))
    def axis(r):
        return np.float32([max(0., r), 1.-abs(r), max(0., -r)])
    return cv2.filter2D(p, -1, np.outer(axis(y), axis(x)), borderType=cv2.BORDER_CONSTANT)


def peaks(p):
    # Pick three non-overlapping locations by support in a 5m neighbourhood.
    support = cv2.GaussianBlur(p, (17, 17), 2.65, borderType=cv2.BORDER_CONSTANT)
    positions, weights = [], []
    for _ in range(3):
        _, value, _, xy = cv2.minMaxLoc(support)
        peak = complex(*xy)
        positions.append(centre(p, peak) if value > 0. else 0j)
        weights.append(min(1., value*44.))
        cv2.circle(support, xy, 8, 0., -1)
    return np.array(positions), np.array(weights)


def shape():
    return np.zeros((SIDE, SIDE), 'f')


class Plane:
    def __init__(self, surface, start, coef, kind='axis'):
        self.map = surface
        self.motion = Motion(surface.angle, coef)
        self.kind = kind
        self.ticks = 0
        self.f = None
        self.anchor = shape()
        for core in surface.cores:
            paint(self.anchor, surface.pixel(core), 3.6, 1.)
        self.anchor = self.anchor.clip(0., 1.)
        self.p = shape()
        paint(self.p, surface.pixel(start), 1.1, 1.)
        if self.p.sum() < 1.:
            raise ValueError('Launch outside grid')
        self.p /= self.p.sum()
        self.slow = 0.
        self.gps_wait = 0
        self.cooldown = 0

    def step(self, s, v, yaw, rise):
        axis, trained = self.motion.tick(s, v, yaw, rise)
        if self.kind == 'prior':
            return v
        if self.kind == 'blended':
            return .5*(axis+trained)
        if self.kind == 'stride':
            return trained
        return axis

    def predict(self, step, floor, rise):
        changed = self.f is not None and self.f != floor
        self.f = floor
        # Pressure reacts later than the first step on a flight. Do not
        # let plan linework wipe out all mass near a vertical connection.
        self.slow = max(rise, .92*self.slow, .9*changed)
        moved = shift(self.p, step)
        self.cooldown = 22 if changed or rise > .45 else max(0, self.cooldown-1)
        if changed:
            moved = cv2.GaussianBlur(moved, (15, 15), 2.2)
            moved *= .025+self.anchor
        if self.kind != 'open':
            amp = min(1., abs(step)*2.)*(1.-.93*self.slow)
            if self.kind in ('soft', 'feedback', 'blended'):
                amp *= .14 if not self.cooldown else .008
            moved *= np.exp(-amp*self.map.walls[floor])
        mass = moved.sum()
        if not np.isfinite(mass) or mass <= 0:
            raise ArithmeticError('No spatial mass')
        # Remove subnormal tails, keep all spatially meaningful modes.
        self.p = cv2.threshold(moved/mass, 1.e-22, 0., cv2.THRESH_TOZERO)[1]

    def update(self, centres, weights, sigma, strength, seed):
        if strength < .001 or weights.sum() <= 0.:
            return
        field = shape()
        rel = weights/weights.sum()
        for location, importance in zip(centres, rel, strict=True):
            if importance > .004:
                paint(field, self.map.pixel(location), sigma, importance)
        mass = field.sum()
        if mass > .01:
            self.p *= 1.+strength*field
            self.p += (seed/mass)*field
            self.p /= self.p.sum()

    def tick(self, floor, heading, velocity, turn, rise, gps, mag, power, wifi, weight, control=None):
        if (not np.isfinite(floor) or int(floor) != floor or floor not in range(4)
                or not all(np.isfinite(x).all() for x in (mag, power, wifi, weight))
                or power.min() < 0 or weight.min() < 0):
            raise ValueError('Invalid evidence')
        step = self.step(heading, velocity, turn, rise)
        self.predict((step*self.map.angle).conjugate(), int(floor), rise)
        self.gps_wait -= 1
        accuracy = gps[2]
        if self.gps_wait <= 0 and 0 < accuracy < 30 and np.isfinite(gps).all():
            self.update([complex(*gps[:2])], np.ones(1), min(20., max(9., accuracy)), .55, 0.)
            self.gps_wait = 8
        # Overlapping magnetic windows are strongly dependent. Limit rate
        # and strength of updates. No assumed independence of Wi-Fi fixes.
        if self.ticks % 2 == 0 and power.max() > .115:
            w = min(1., power.max())
            self.update(mag, power**2, 3.75, 3.2*w, .028*w**2)
        if weight.sum() > .1:
            w = min(1., weight.sum())
            self.update(wifi, weight**1.4, 4.1, 8.*w**1.5, .04*w**2)
        if self.kind in ('feedback', 'blended') and self.ticks % 4 == 0:
            if control is None or not np.isfinite(control).all() or control[2] != floor:
                raise ValueError('Missing simultaneous control')
            self.update([complex(*control[:2])], np.ones(1), 7., .68, .018)
        self.ticks += 1
        points, conf = peaks(self.p)
        return self.map.metric(points), conf, step


class Display:
    def __init__(self):
        self.pos = None
        self.speed = 0j

    def tick(self, target, step, floor):
        if not np.isfinite(target) or not isfinite(abs(step)):
            raise ValueError('Non-finite estimate')
        if self.pos is None:
            self.pos = target
        else:
            v = cap(step, 1.5)
            correction = target-self.pos-v
            move = v+cap(.4*correction, 1.18)
            if dot(move, self.speed) < -1.e-8 and dot(move, v) < -1.e-8:
                move *= .4
            self.speed = cap(move, 1.5)
            self.pos += self.speed
        return (self.pos.real, self.pos.imag, floor)
