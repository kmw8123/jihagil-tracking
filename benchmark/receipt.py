"""Causal Android prototype observation gates, before route-dependent rendering.

Times are seconds relative to a session clock. Rows must be in receipt order.
Positions must already be valid station-projected horizontal metres.
"""
from math import hypot, isfinite

import numpy as np

__all__ = ["AndroidFilter", "fused_mask", "app_mask"]


def _millis(t):
    # Reconstruct an elapsedRealtime reading well after device boot. In Java
    # zero is a sentinel for "no fix yet", not the experiment's time origin.
    return 86_400_000 + round(t * 1_000_000_000) // 1_000_000


class AndroidFilter:
    """One active, foreground StationActivity subscription with precise permission."""

    def __init__(self):
        self.latest_ms = 0
        self.last_gps_ms = 0

    def accept(self, t_s, accuracy_m, provider="fused", now_s=None):
        """Evaluate one valid-coordinate callback, using *reported* accuracy."""
        if now_s is None:
            now_s = t_s
        if not all(map(isfinite, (t_s, now_s, accuracy_m))) or accuracy_m <= 0:
            return False
        stamp = _millis(float(t_s))
        age = _millis(float(now_s)) - stamp
        if stamp <= self.latest_ms or not -1000 <= age <= 6000:
            return False
        gps = provider == "gps"
        if not gps and self.last_gps_ms > 0 and stamp - self.last_gps_ms < 2500:
            return False
        if accuracy_m > 35:
            return False
        # This order matters. Even a GPS fix suppressed by the 350 ms limiter
        # can suppress network and fused callbacks for the next 2.5 seconds.
        if gps:
            self.last_gps_ms = stamp
        if self.latest_ms and stamp - self.latest_ms < 350:
            return False
        self.latest_ms = stamp
        return True


def _inputs(t_s, accuracy_m, now_s):
    t = np.asarray(t_s, dtype=float)
    if t.ndim != 1:
        raise ValueError("Expected a 1-D time vector in seconds")
    a = np.broadcast_to(np.asarray(accuracy_m, dtype=float), t.shape)
    now = t if now_s is None else np.broadcast_to(np.asarray(now_s, dtype=float), t.shape)
    return t, a, now


def fused_mask(t_s, accuracy_m, now_s=None):
    """StationActivity acceptance for a single fused source. No arrival lag by default."""
    t, a, now = _inputs(t_s, accuracy_m, now_s)
    gate = AndroidFilter()
    return np.fromiter((gate.accept(ts, acc, now_s=recv)
                        for ts, acc, recv in zip(t, a, now)), dtype=bool, count=len(t))


def _points(value, n):
    z = np.asarray(value)
    if np.iscomplexobj(z):
        z = np.stack((z.real, z.imag), axis=-1)
    if z.size == 0 and n == 0:
        return np.empty((0, 2))
    if z.shape != (n, 2):
        raise ValueError("Expected N by 2 real or N complex projected positions")
    return z.astype(float, copy=False)


def app_mask(t_s, xy_m, accuracy_m, origin_m=(0., 0.), *, now_s=None, provider="fused"):
    """StationActivity + GpsWalker.receive acceptance in normal station mode.

    Includes initial distance check, implausible speeds and large-jump recovery.
    No off-site walk test, route-progress logic, coordinate conversion or scoring.
    This only returns a mask. No offset is applied to the source positions.
    """
    t, a, now = _inputs(t_s, accuracy_m, now_s)
    providers = np.broadcast_to(provider, t.shape)
    xy = _points(xy_m, len(t))
    ox, oz = _points([origin_m], 1)[0]
    if not isfinite(ox) or not isfinite(oz):
        raise ValueError("Origin must be finite")
    mask = np.zeros(len(t), dtype=bool)
    gate = AndroidFilter()
    last = recovery = None
    for i, (x, z) in enumerate(xy):
        if not isfinite(x) or not isfinite(z) or not gate.accept(t[i], a[i], providers[i], now[i]):
            continue
        stamp = gate.latest_ms
        if last is None:
            if hypot(x-ox, z-oz) > max(55, 2*a[i]):
                continue
        else:
            px, pz, at = last
            step = hypot(x-px, z-pz)
            dt = (stamp-at)/1000
            if dt <= 0 or step > max(4, 5*dt + min(7, a[i])):
                continue
            if step > 35:
                other = recovery
                recovery = x, z, stamp
                if other is None:
                    continue
                rx, rz, when = other
                elapsed = (stamp-when)/1000
                if not 0 < elapsed <= 5 or hypot(x-rx, z-rz) > 4*elapsed+2:
                    continue
        recovery = None
        last = x, z, stamp
        mask[i] = True
    return mask
