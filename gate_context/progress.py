"""One-way causal progress through an entire bank. No planned route input."""
from dataclasses import dataclass
from math import hypot, isfinite
from station_passages.graph import _point


@dataclass(frozen=True)
class Bank:
    level: int
    east: float
    north: float
    ux: float
    uy: float
    half: float
    width: float  # full envelope, including the spaces between lanes

    def __post_init__(self):
        if (not all(isfinite(v) for v in vars(self).values()) or int(self.level)!=self.level
                or self.half<=0 or self.width<=0 or abs(hypot(self.ux,self.uy)-1)>1.e-8):
            raise ValueError('Invalid bank frame')

    def project(self, p):
        x, y = p[0]-self.east, p[1]-self.north
        return x*self.ux+y*self.uy, y*self.ux-x*self.uy


@dataclass(frozen=True)
class Crossing:
    bank: int
    direction: int


class Tracker:
    """Report a bank and its signed crossing only at completion. Arms are private."""
    def __init__(self, banks):
        self.banks = tuple(banks)
        if not self.banks:
            raise ValueError('No gate banks')
        self.by_floor = {}
        for i, b in enumerate(self.banks):
            self.by_floor.setdefault(b.level, []).append((i, b))
        self.reset()

    def reset(self):
        self._previous = None
        self._active = {}
        self.ambiguous = False

    def tick(self, point):
        """EN metres, integer floor or None. A gap or floor change clears partial evidence."""
        p = _point(point)
        previous = self._previous
        self._previous = p
        self.ambiguous = False
        if p is None or previous is None or p[2] != previous[2]:
            self._active.clear()
            return None
        events = []
        step = hypot(p[0]-previous[0],p[1]-previous[1])
        eps = 1.e-7
        for i, b in self.by_floor.get(p[2],()):
            prior = self._active.pop(i,None)
            if step>b.half+eps:
                continue
            u, v = b.project(previous)
            s, t = b.project(p)
            if prior is None:
                sign = 1 if s>u else -1
                if u*sign > -b.half+eps or s*sign <= -b.half+eps:
                    continue
                # The trajectory enters the near end, not just the side wall.
                side = v+(t-v)*(-sign*b.half-u)/(s-u)
                if abs(side)>b.width*.5+eps:
                    continue
                middle = False
            else:
                sign, middle = prior
            if s*sign < -b.half-eps:
                continue
            if s*sign >= b.half-eps:
                if middle and (s-u)*sign>0:
                    side = v+(t-v)*(sign*b.half-u)/(s-u)
                    if abs(side)<=b.width*.5+eps:
                        events.append(Crossing(i,sign))
                continue
            if abs(t)<=b.width*.5+eps:
                self._active[i] = (sign,s*sign>=-eps)
        if len(events)>1:
            self.ambiguous = True
        return events[0] if len(events)==1 else None
