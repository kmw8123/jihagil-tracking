"""Use a single policy for every reception schedule."""
import numpy as np
from field16 import memory
from . import longer, guard

METHODS = ('memory', 'fixed', 'adaptive', 'relative', 'double', 'double_guard',
           'transfer', 'cross', 'cross_guard')


def ordered(z, score):
    order = np.argsort(-score, axis=1, kind='stable')
    return np.take_along_axis(z, order, axis=1), np.take_along_axis(score, order, axis=1)


def candidates(d):
    z, p, q = d['z'], d['relative'], d['transfer']
    long = (d['long_z'], d['long_p'])
    # The learned score and the kernel can disagree. Keep geometric mean
    # close to zero when both disagree about a match.
    joint = np.sqrt(p*q)
    return dict(relative=(z, p), transfer=ordered(z, q),
                double=longer.combine(z, p, *long),
                cross=longer.combine(*ordered(z, joint), *long))


def matches(hits, level, velocity):
    groups = {}
    for k, (z, p) in hits.items():
        peaks = memory.clusters(z, p, np.zeros_like(p))
        groups[k] = memory.consensus(*peaks, level, velocity)
    return groups


def generate(index, groups, view, age, velocity):
    options = dict(prior=view)
    for k, obs in groups.items():
        options[k] = memory.render(view, age, velocity, *obs)
    for key, name, adapt in [('memory', 'fixed', False), ('memory', 'adaptive', True),
                             ('double', 'double_guard', True), ('cross', 'cross_guard', True)]:
        options[name] = guard.render(index, view, age, velocity, groups[key], adapt)
    if set(options) != {'prior', *METHODS}:
        raise ValueError('Policy set changed')
    return options
