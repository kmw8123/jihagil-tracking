"""One-pass facility context using only the current and past motion estimates."""
from dataclasses import dataclass

import numpy as np

from .links import Link


def dist(a, b):
    return float(np.hypot(*(a - b)))


@dataclass(frozen=True)
class Snapshot:
    level: int
    phase: str
    kind: str | None = None
    changed: bool = False
    direction: str | None = None
    uid: str | None = None


class _Trial:
    def __init__(self, link: Link, t, h):
        self.link = link
        self.t0 = t
        self.h0 = h
        self.start, self.end = link.xyz[[0, -1], :2]
        self.phase = "entered"
        self.mid = 0
        self.progress = 0.
        self.at = None
        self.last_h = None
        self.cost = self.samples = 0
        path = link.xyz[:, :2]
        delta = np.diff(path, axis=0)
        ds = np.linalg.norm(delta, axis=1)
        ok = ds > 1e-5
        self.starts = path[:-1][ok]
        self.ds = ds[ok]
        self.axis = delta[ok] / self.ds[:, None]
        self.prefix = np.cumsum(self.ds) - self.ds
        self.length = self.ds.sum()

    def project(self, p):
        d = p - self.starts
        offset = np.clip((d * self.axis).sum(axis=1), 0, self.ds)
        residual = np.linalg.norm(d - self.axis * offset[:, None], axis=1)
        i = int(residual.argmin())
        return (self.prefix[i] + offset[i]) / self.length, residual[i]

    def walk(self, t, p, h):
        r, error = self.project(p)
        if error > 1.15 or (self.progress - r) * self.length > 1.1:
            return False
        self.cost += error
        self.samples += 1
        self.progress = max(self.progress, r)
        if .18 <= r <= .81:
            self.mid += 1
            self.phase = "moving"
        if self.mid and r < .1:
            return False
        if (self.mid >= 2 and r >= .93 and dist(p, self.end) <= 1.25
                and t - self.t0 >= max(3., self.length / 3.2)):
            # If a pressure baseline existed, flat, opposite, missing or excessive
            # displacement cannot be replaced by a successful horizontal match.
            if self.h0 is not None:
                if h is None or not .5 <= (h - self.h0) / self.link.rise <= 1.5:
                    return False
            if self.at is None:
                self.at = t
            self.phase = "landing"
            if t - self.at >= .45:
                self.phase = "confirmed"
        else:
            self.at = None
        return True

    def lift(self, t, p, h):
        if self.h0 is None or h is None:
            return False
        delta = h - self.h0
        frac = delta / self.link.rise
        if frac < -.15 or frac > 1.3:
            return False
        if min(dist(p, self.start), dist(p, self.end)) > 2.6:
            return False
        if .18 <= frac <= .8:
            self.mid += 1
            self.phase = "moving"
        if self.mid and frac < .08:
            return False
        # An intermediate stop must not select a floor while still in the lift.
        if self.mid >= 2 and abs(delta - self.link.rise) <= min(1.1, abs(self.link.rise)*.2):
            if self.at is None:
                if dist(p, self.end) > 1.15:
                    return True
                self.at, self.last_h = t, h
            if abs(h-self.last_h) > .45:
                self.at = self.last_h = None
                return True
            self.phase = "landing"
            if (t - self.t0 >= 4 and t - self.at >= 1.5 and dist(p, self.end) >= 1.65):
                self.phase = "confirmed"
        else:
            self.at = self.last_h = None
        return True

    def accept(self, t, p, h):
        if t - self.t0 > 120:
            return False
        if self.link.kind == "elevator":
            return self.lift(t, p, h)
        return self.walk(t, p, h)

    def score(self):
        return self.cost / max(1, self.samples)


class Context:
    """Create one instance per trip. Only the known starting level is supplied."""
    def __init__(self, links, start_level):
        self.links = tuple(links)
        if not self.links or not any(start_level in (e.source, e.target) for e in self.links):
            raise ValueError("Unknown starting level")
        self.level = int(start_level)
        self.active = {}
        self.lock = None
        self.last = self.last_p = None

    def step(self, t_s, east_m, north_m, *, relative_height_m=None, horizontal_sigma_m=None):
        """Causal sample in local metres and seconds. Height is a sensor estimate."""
        t = float(t_s)
        if not np.isfinite(t) or t < 0 or (self.last is not None and t <= self.last):
            raise ValueError("Expected strictly increasing seconds")
        dt = t - self.last if self.last is not None else None
        self.last = t
        p = np.array([east_m, north_m], float)
        h = relative_height_m
        if h is not None and not np.isfinite(h):
            h = None
        if (not np.isfinite(p).all() or (horizontal_sigma_m is not None
                and not 0 <= horizontal_sigma_m <= 1.5)):
            self.active.clear()
            self.last_p = None
            return Snapshot(self.level, "unknown")
        if (dt is not None and (dt > 2.0 or (self.last_p is not None
                and dist(p, self.last_p) > 3.8*dt + .75))):
            self.active.clear()
            self.last_p = p
            return Snapshot(self.level, "unknown")
        self.last_p = p
        if self.lock is not None:
            then, landing = self.lock
            if t - then < 2. or dist(p, landing) < 2.75:
                return Snapshot(self.level, "release")
            self.lock = None

        for e in self.links:
            if (e.source == self.level and e.uid not in self.active
                    and dist(p, e.xyz[0, :2]) <= 1.15
                    and (e.kind != "elevator" or h is not None)):
                self.active[e.uid] = _Trial(e, t, h)
        self.active = {k: v for k, v in self.active.items() if v.accept(t, p, h)}
        if not self.active:
            return Snapshot(self.level, "idle")
        done = sorted((a for a in self.active.values() if a.phase == "confirmed"),
                      key=lambda a: a.score())
        if done:
            best = done[0]
            e = best.link
            if any((a.link.kind, a.link.target) != (e.kind, e.target)
                   and a.score() - best.score() < .2 for a in done):
                self.active.clear()
                return Snapshot(self.level, "ambiguous")
            self.level = e.target
            self.lock = t, best.end
            self.active.clear()
            return Snapshot(self.level, "confirmed", e.kind, True,
                            "up" if e.target > e.source else "down", e.uid)
        rank = {"entered": 0, "moving": 1, "landing": 2}
        best = min(self.active.values(), key=lambda a: (-rank[a.phase], a.score()))
        return Snapshot(self.level, best.phase, best.link.kind)
