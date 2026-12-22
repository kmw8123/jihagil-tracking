"""Small causal display corrections with the last published model as a control."""
import numpy as np
from route_transfer.online import cap
from .filter import Plane, Display

VARIANTS = ('grid','blend','near','limit','trust','outage','support','nearby')


def adjusted(control, proposed, peak, age):
    if np.isnan(age) or age < 0 or not np.isfinite(control) or not np.isfinite(proposed):
        raise ValueError('Invalid position')
    d = proposed-control
    strength = min(1., max(0., (peak-.03)/.17))
    # Limit the effect of far disagreements. Wi-Fi and magnetic evidence
    # are shared with the control, so confidence is not an independent fix.
    elapsed = min(1., max(0., (age-4.)/16.))
    agreement = 1./(1.+(abs(d)/16.)**4)
    support = .4+.6*strength
    return dict(grid=proposed, blend=control+.55*d, near=control+.9*agreement*d,
                limit=control+.95*cap(d, 12.),
                trust=control+support*cap(d, 16.),
                outage=control+(.26+.74*elapsed)*cap(d, 23.),
                support=control+(.35+.65*elapsed)*support*cap(d, 15.),
                nearby=control+(.53+.47*elapsed)*agreement*d)


class Guide:
    def __init__(self, surface, start, coef, kind='soft'):
        self.plane = Plane(surface, start, coef, kind)
        self.views = {k: Display() for k in VARIANTS}

    def tick(self, sensors, age):
        f = sensors[0]
        control = sensors[-1]
        if control[2] != f or (age != 0. and np.any(sensors[-2])):
            raise ValueError('Floor mismatch or suppressed Wi-Fi')
        pos, mass, step = self.plane.tick(*sensors)
        targets = adjusted(complex(*control[:2]), pos[0], mass[0], age)
        return ({k:self.views[k].tick(targets[k], step, f) for k in VARIANTS}, pos, mass)


def simulate(geo, start, coef, kind, sensors):
    state = Guide(geo, start, coef, kind)
    rows, peaks, weights = zip(*(state.tick(*event) for event in sensors))
    return ({k:np.asarray([row[k] for row in rows]) for k in VARIANTS},
            np.asarray(peaks), np.asarray(weights))
