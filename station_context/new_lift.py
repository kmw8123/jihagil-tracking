"""Optional elevator context. The original tracker remains unchanged."""
from collections import deque

import numpy as np

from .tracker import Context, Snapshot, dist


class _Ride:
    def __init__(self, edge, t, h):
        self.edge = edge
        self.t0, self.h0 = t, h
        self.start, self.end = edge.xyz[[0, -1], :2]
        self.window = deque()
        self.mid = 0
        self.phase = "entered"
        self.anchor = None
        self.stop_time = None
        self.stop_height = None
        self.away = 0
        self.previous = 0.
        self.tol = min(1.8, .55 + .15*abs(edge.rise))

    def _near_shaft(self, p):
        # Several mapped doors open onto opposite sides of one shaft.
        axis = self.end - self.start
        r = (p - self.start) @ axis / max(1e-6, axis @ axis)
        return dist(p, self.start + max(0., min(1., r))*axis) <= 2.2

    def step(self, t, p, h):
        if t - self.t0 > 120.:
            return False
        if self.anchor is None and not self._near_shaft(p):
            return False
        delta = h - self.h0
        f = delta / self.edge.rise
        if f < -.15 or f > 1 + self.tol / abs(self.edge.rise):
            return False
        if .13 <= f <= .78:
            self.mid += 1
            self.phase = "moving"
        if self.mid and f < .06:
            return False

        # Use only recent samples. A brief levelling of height during ascent
        # is insufficient without a stable plateau at a mapped landing.
        self.window.append((t, p, h))
        while self.window[0][0] < t - 1.1:
            self.window.popleft()
        if self.mid < 2 or len(self.window) < 3 or t - self.window[0][0] < .8:
            return True
        heights = [row[2] for row in self.window]
        plateau = sum(heights) / len(heights)
        if (max(heights) - min(heights) > .48 or
                abs(plateau - self.h0 - self.edge.rise) > self.tol or
                (self.anchor is not None and abs(plateau - self.stop_height) > .48)):
            self.anchor = None
            self.away = self.previous = 0
            self.phase = "moving"
            return True

        # The median car position at rest shares a persistent horizontal bias
        # with the following walk. Use relative exit travel, not absolute range.
        if self.anchor is None:
            anchor = np.median([row[1] for row in self.window], axis=0)
            if dist(anchor, self.end) > 2.2:
                return True
            self.anchor = anchor
            self.stop_height = plateau
            self.stop_time = self.window[0][0]
            self.phase = "landing"
        r = dist(p, self.anchor)
        if r > 3.5:
            return False
        if r < .25 or r < self.previous - .25:
            self.away = 0
        elif r > self.previous + .12:
            self.away += 1
        self.previous = r
        if (self.away >= 3 and r >= 1.2 and t - self.t0 >= 4.
                and t - self.stop_time >= 1.5):
            self.phase = "confirmed"
        return True


class LiftContext(Context):
    """Context.step-compatible adapter. No endpoint, route or destination input."""
    def __init__(self, links, start_level):
        super().__init__(links, start_level)
        self.lifts = tuple(e for e in self.links if e.kind == "elevator")
        self.links = tuple(e for e in self.links if e.kind != "elevator")
        self.rides = {}
        self.retired = {}

    def step(self, t_s, east_m, north_m, *, relative_height_m=None, horizontal_sigma_m=None):
        state = super().step(t_s, east_m, north_m, relative_height_m=relative_height_m,
                             horizontal_sigma_m=horizontal_sigma_m)
        h = relative_height_m
        if state.phase in ("release", "unknown", "ambiguous", "confirmed") or (
                h is None or not np.isfinite(h)):
            self.rides.clear()
            self.retired.clear()
            return state

        t, p = self.last, self.last_p
        for e in self.lifts:
            if e.source != self.level or e.uid in self.rides:
                continue
            if dist(p, e.xyz[0, :2]) > 2.0:
                self.retired.pop(e.uid, None)
                continue
            # Don't restart an intermediate-floor candidate in mid-flight
            # just because its signed height change has been exceeded.
            if e.uid in self.retired and abs(h - self.retired[e.uid]) > .5:
                continue
            self.retired.pop(e.uid, None)
            self.rides[e.uid] = _Ride(e, t, h)

        for uid, ride in tuple(self.rides.items()):
            if not ride.step(t, p, h):
                self.retired[uid] = ride.h0
                del self.rides[uid]
        done = [a for a in self.rides.values() if a.phase == "confirmed"]
        if done:
            self.active.clear()
            self.rides.clear()
            self.retired.clear()
            if len({a.edge.target for a in done}) != 1:
                return Snapshot(self.level, "ambiguous")
            ride = min(done, key=lambda a: abs(a.stop_height - a.h0 - a.edge.rise))
            self.level = ride.edge.target
            self.lock = t, ride.anchor
            direction = "up" if ride.edge.target > ride.edge.source else "down"
            return Snapshot(self.level, "confirmed", "elevator", True, direction, ride.edge.uid)
        for phase in ("landing", "moving", "entered"):
            if state.phase == phase:
                return state
            if any(a.phase == phase for a in self.rides.values()):
                return Snapshot(self.level, phase, "elevator")
        return state
