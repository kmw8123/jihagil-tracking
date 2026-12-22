"""Run the cross-site and two-length candidates as bounded-memory streams."""
from collections import deque
import numpy as np
from field16 import memory, sequence
from . import guard, relative, longer, options


class Stream:
    """Consumes preprocessed half-second observations, not evaluation labels."""
    def __init__(self, bank, long_bank, net):
        self.net = net
        self.short = {}
        for f in np.unique(bank.floor):
            ref = bank.level(f)
            self.short[f] = ref, relative.key(ref.trail)
        self.long = longer.Live(long_bank)
        self.window = deque(maxlen=81)
        self.history = {}
        self.states = {}
        index = guard.atlas(bank)
        for mode in ('relative', 'transfer', 'double', 'cross'):
            self.history[mode] = deque(maxlen=19)
            self.states[mode] = memory.Blend()
            if mode in ('double', 'cross'):
                self.states[mode+'_guard'] = guard.Online(index)
        self.floor = None

    def match(self):
        inputs = tuple(np.asarray(a) for a in zip(*self.window, strict=True))
        d = relative.empty(1)
        d['long_z'], d['long_p'] = self.long(*inputs)
        x = sequence.profile(*inputs[:-1])
        level = inputs[-1]
        good = np.isfinite(inputs[0]).all(1)
        start = np.flatnonzero(np.r_[True, (np.diff(level) != 0) | ~good[:-1]])[-1]
        if abs(inputs[1][start+1:]).sum() < sequence.LAGS[-1]:
            return options.candidates(d)
        if (self.floor in self.short and len(x.tick) and x.tick[-1] == len(self.window)-1):
            x = x.select(slice(-1, None))
            x.tick[:] = 0
            y, keys = self.short[self.floor]
            relative.apply(self.net, x, y, (relative.key(x), keys), d)
        return options.candidates(d)

    def tick(self, field, relative_step, heading, quality, step, prior, age):
        if (np.shape(field) != (6,) or np.shape(prior) != (3,) or np.isnan(age) or age < 0.
                or not np.isfinite([relative_step, heading, quality, step]).all()):
            raise ValueError('Invalid observation')
        if not np.isfinite(prior).all():
            self.floor = None
            self.window.clear()
            for state in self.states.values():
                if isinstance(state, guard.Online):
                    state.rows.clear()
                    state.state = memory.Blend()
                else:
                    state.__init__()
            return {k: np.full(3, np.nan) for k in self.states}
        level = prior[2]
        if self.floor != level:
            self.floor = level
            for q in self.history.values():
                q.clear()
        # Keep up to 18 orientation observations even across a landing,
        # as in the batch bearing calculation. Reject profiles crossing it.
        self.window.append((np.array(field, copy=True), relative_step, heading, quality, level))
        hits = self.match()
        result = {}
        for k, (z, p) in hits.items():
            hyp, mass = memory.clusters(z, p, np.zeros_like(p))
            q = self.history[k]
            q.append((hyp[0], mass[0], level, step))
            loc, power = memory.consensus(*(np.asarray(x) for x in zip(*q, strict=True)))
            args = prior, age, step, loc[-1], power[-1]
            result[k] = self.states[k].step(*args)
            if k+'_guard' in self.states:
                result[k+'_guard'] = self.states[k+'_guard'].step(*args)
        return result
