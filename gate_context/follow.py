"""Delay a proposed bank event until forward travel continues beyond the exit."""
from collections import Counter, deque
from math import hypot, sqrt
from statistics import median
from station_passages.graph import _point
from .progress import Tracker


class Follow:
    """Fixed cadence. Unknown or unobserved ticks must be None. No route input."""
    def __init__(self, banks):
        self.raw = Tracker(banks)
        self.reset()

    def reset(self):
        self.raw.reset()
        self.last = None
        self.speeds = deque(maxlen=3)
        self.proposal = None
        self.pending = None
        self.guard = None
        self.counts = Counter()
        self.wait = 0

    def _cancel(self, why):
        if self.pending:
            self.counts[why] += 1
            self.guard = self.pending
            self.pending = None

    def tick(self, point):
        p = _point(point)
        prev, self.last = self.last, p
        self.proposal = self.raw.tick(point)
        if p is None or prev is None or p[2]!=prev[2]:
            self._cancel('gap')
            self.guard = None
            self.speeds.clear()
            return None
        speed = hypot(p[0]-prev[0],p[1]-prev[1])
        if speed>1.e-7:
            self.speeds.append(speed)
        if self.guard:
            bank = self.raw.banks[self.guard.bank]
            along, side = bank.project(p)
            if abs(along)>2*bank.half or abs(side)>bank.width/2+bank.half:
                self.guard = None
        if self.raw.ambiguous:
            self._cancel('conflict')
            return None
        if self.proposal:
            self._cancel('conflict')
            if (self.guard and self.guard.bank==self.proposal.bank and
                    self.guard.direction==-self.proposal.direction):
                self.counts['retrace'] += 1
                self.guard = None
                return None
            self.pending = self.proposal
            self.reference = median(self.speeds)
            self.wait = 0
            return None
        if not self.pending:
            return None
        self.wait += 1
        bank = self.raw.banks[self.pending.bank]
        sign = self.pending.direction
        u, _ = bank.project(prev)
        v, _ = bank.project(p)
        forward = sign*(v-u)
        if speed>bank.half+1.e-7:
            self._cancel('gap')
        elif forward < -1.e-7:
            self._cancel('reverse')
        elif speed<self.reference*.5:
            self.counts['paused_ticks'] += 1
            if self.wait*self.reference > 2*bank.half:
                self._cancel('timeout')
        elif forward < speed/sqrt(2):
            self._cancel('turn')
        elif speed > 2*self.reference:
            self._cancel('speed')
        elif sign*v >= 2*bank.half:
            event, self.pending = self.pending, None
            return event
        return None
