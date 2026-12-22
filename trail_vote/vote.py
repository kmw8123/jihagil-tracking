"""Keep magnetic hypotheses alive through short outages and heading changes."""
import numpy as np
from route_transfer.online import cap

WINDOW = 40
WARMUP = 24
NAMES = ('instant', 'history', 'ranked', 'parallel', 'temporal')


def grid(levels, ticks):
    n = len(levels)
    ix = np.arange(n)
    start = np.maximum.accumulate(np.where(np.r_[True, np.diff(levels) != 0.], ix, 0))
    j = ix[:, None]-np.arange(0, ticks+1, 2)
    return j.clip(0), (j >= start[:, None]) & np.isfinite(levels[:, None])


def evidence(d, levels, v):
    j, present = grid(levels, WARMUP)
    path = np.cumsum(v)
    size = present.sum(1).clip(1)
    def avg(x):
        return (x*present).sum(1)/size
    main = avg(d['cross_leader'][j])
    aux = avg(d['transfer_leader'][j])
    pos, power = d['cross_pos'], d['cross_power']
    agreement = abs(pos[:, None]-d['cross_pos'][j]-(path[:, None]-path[j]))
    coherent = avg((agreement < 3.) & (power[j] > .12))
    # Concentration is only a heuristic: both scores use the same sensor.
    scale = np.sqrt((aux*main).clip(0.))
    support = np.minimum(1., (.15+scale)/.55)
    strength = (power > .12)*np.sqrt(power)*support*(.20+.80*coherent)
    return strength


def registered(d, levels, v, turn):
    n = len(levels)
    if any(np.shape(x) != (n,) or not np.isfinite(x).all() for x in (v, turn)):
        raise ValueError('Invalid IMU clock')
    strength = evidence(d, levels, v)
    j, valid = grid(levels, WINDOW)
    path = np.cumsum(v)
    arc = np.cumsum(abs(v))
    yaw = np.cumsum(turn)
    angle = abs(np.angle(np.exp(1j*(yaw[:, None]-yaw[j]))))
    moving = path[:, None]-path[j]
    decay = np.exp(-(arc[:, None]-arc[j])/30.-np.arange(j.shape[1])/60.-angle/3.)
    p = strength[j]*valid*decay
    z = d['cross_pos'][j]+moving
    # Pick a distinct second and third mode before admitting the new
    # temporal model as a voter. Never average two remote corridors.
    index = np.arange(n)
    centres = np.zeros((n, 3), complex)
    weight = np.zeros((n, 3))
    for k in range(3):
        best = p.argmax(1)
        best_z = z[index, best]
        w = p*np.exp(-.5*(abs(z-best_z[:, None])/3.)**2)
        centres[:, k] = (z*w).sum(1)/w.sum(1).clip(1.e-9)
        weight[:, k] = p[index, best]
        p[abs(z-best_z[:, None]) <= 6.] = 0.
    return centres, weight, strength


def hypotheses(d, levels, v, turn):
    centres, weight, current = registered(d, levels, v, turn)
    instant = d['cross_pos'][:, None], current[:, None]
    history = centres[:, :1], weight[:, :1]
    # A high learned score is not a probability: some unseen buildings
    # are systematic outliers. Require support along a travelled arc.
    prob = np.asarray(d['prob'])
    sustained = np.clip((d['hits']-1)/3., 0., 1.)*np.minimum(1., d['distance']/4.)
    power = np.sqrt(prob)*sustained*np.exp(-d['newest']/17.)
    z = d['z']
    agreement = np.exp(-.5*(abs(centres[:, :, None]-z[:, None, :])/4.)**2)
    neural = (agreement*power[:, None, :]).max(2)
    # The earlier site model is an additional check only. It cannot suppress
    # a plausible hypothesis without evidence from the other two models.
    old_z, old_p = d['memory_pos'], d['memory_power']
    old = np.exp(-.5*(abs(centres-old_z[:, None])/4.)**2)*old_p[:, None]
    parallel = weight*(.83+.42*old)
    both = parallel*(.82+.72*neural)
    return dict(instant=instant, history=history, ranked=(z, power),
                parallel=(centres, parallel), temporal=(centres, both))


class Screen:
    """The incumbent and all alternatives advance using measured inertial motion."""
    def __init__(self):
        self.point = self.floor = self.last = None
        self.strength = 0.

    def step(self, prior, age, delta, z, p):
        if (np.isnan(age) or age < 0. or not np.isfinite(delta) or len(z) != len(p)
                or not len(p) or np.shape(prior) != (3,) or not np.isfinite(p).all()
                or not np.isfinite(z).all() or min(p) < 0.):
            raise ValueError('Malformed observation')
        if not np.isfinite(prior).all():
            self.__init__()
            return np.full(3, np.nan)
        base = complex(*prior[:2])
        if self.floor != prior[2]:
            self.floor = prior[2]
            self.point, self.strength = None, 0.
        stale = min(1., max(0., (age-3.)/15.))
        self.strength *= .89
        if self.point is not None:
            self.point += delta
        top = 0.
        best = None
        for pos, conf in zip(z, p, strict=True):
            # A stationary phone cannot teleport to a far corridor. Permit
            # large corrections only for a sustained fix under radio loss.
            gap = abs(base-pos)/(7.+40.*stale)
            trust = float(conf)/((1.+gap*gap)**.55)
            if self.point is not None and abs(pos-self.point) <= 5.:
                trust *= 1.09
            if trust > top:
                best, top = pos, trust
        if top > .14:
            if self.point is not None and abs(best-self.point) <= 6.:
                self.point += cap(.40*(best-self.point), 1.2)
                self.strength = .55*self.strength/.89+.45*top
            elif top > self.strength+.075:
                self.point, self.strength = best, top*.65
        if self.strength < .06:
            self.point = None
            self.strength = 0.
        target = base
        if self.point is not None:
            trust = min(1., max(0., (self.strength-.09)/.35))
            target += (.52+.48*stale)*trust*cap(self.point-base, 8.+36.*stale)
        if self.last is None:
            self.last = base
        else:
            predicted = self.last+cap(delta, 1.5)
            self.last += cap(predicted+cap(.29*(target-predicted), 1.13)-self.last, 1.5)
        return self.last.real, self.last.imag, self.floor


def render(view, age, delta, proposals):
    state = Screen()
    return np.asarray([state.step(*r) for r in zip(view, age, delta, *proposals, strict=True)])
