"""Bounded temporal state above the previous per-tick magnetic matchers."""
from collections import deque
import numpy as np
from field16 import memory
from match_guard import guard
from . import tracks, vote, observations, handoff


class Stream:
    def __init__(self, tree, index):
        self.tree = tree
        self.index = index
        self.reset()

    def reset(self):
        self.guard = guard.Online(self.index)
        self.old = memory.Blend()
        self.screens = {k: vote.Screen() for k in vote.NAMES}
        self.smoothers = {k: handoff.Smooth(delay) for k, (_, delay) in handoff.MODES.items()}
        self.clock = deque(maxlen=vote.WARMUP+vote.WINDOW+1)
        self.past = {k: deque(maxlen=tracks.SPAN+1 if k == 'relative' else 19)
                     for k in observations.BRANCHES}
        self.summary = deque(maxlen=self.clock.maxlen)

    def tick(self, prior, age, velocity, turn, peaks):
        if (np.shape(prior) != (3,) or np.isnan(age) or age < 0.
                or not np.isfinite([velocity, turn]).all() or set(peaks) != set(self.past)):
            raise ValueError('Check the four magnetic inputs and their clock')
        if not np.isfinite(prior).all():
            self.reset()
            return {k: np.full(3, np.nan) for k in ['memory', 'cross_guard', *self.screens, *self.smoothers]}
        for z, p in peaks.values():
            if (np.shape(z) != (4,) or np.shape(p) != (4,) or np.any(p < 0.)
                    or not np.isfinite(z).all() or not np.isfinite(p).all()):
                raise ValueError('Invalid magnetic candidates')
        self.clock.append((prior[2], velocity, turn))
        level, v, yaw = (np.asarray(g) for g in zip(*self.clock, strict=True))
        now = {}
        for name, (points, conf) in peaks.items():
            self.past[name].append((points.copy(), conf.copy()))
            z, p = (np.asarray(a) for a in zip(*self.past[name], strict=True))
            n = len(z)
            if name == 'relative':
                out = observations.summarize(self.tree, (z, p), level[-n:], v[-n:], [n-1])
                now.update({k: u[0] for k, u in out.items()})
            if name in ('memory', 'cross'):
                loc, w = memory.consensus(z, p, level[-n:], v[-n:])
                now[name+'_pos'], now[name+'_power'] = loc[-1], w[-1]
            now[name+'_leader'] = conf[0]
        self.summary.append(now)
        d = {k: np.asarray([u[k] for u in self.summary]) for k in now}
        tracks_now = vote.hypotheses(d, level, v, yaw)
        ref = self.guard.step(prior, age, velocity, now['cross_pos'], now['cross_power'])
        display = dict(cross_guard=ref, memory=self.old.step(prior, age, velocity,
                        now['memory_pos'], now['memory_power']))
        for key, screen in self.screens.items():
            z, p = tracks_now[key]
            display[key] = screen.step(prior, age, velocity, z[-1], p[-1])
        for key, screen in self.smoothers.items():
            z, p = tracks_now[handoff.MODES[key][0]]
            display[key] = screen.step(ref, age, velocity, z[-1], p[-1])
        return display
