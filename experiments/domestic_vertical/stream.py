"""Streaming direction alarms. Only measured time, received time and hPa enter."""
from collections import deque
from dataclasses import dataclass
from math import isfinite, log
from statistics import median


@dataclass(frozen=True)
class Alarm:
    seconds: float
    direction: int
    # The first tick that confirmed a plateau, never a backdated timestamp.
    settled: float | None = None


class Monitor:
    """Feed packets in receipt order. Call tick every 0.5 s, including gaps."""

    def __init__(self, max_age=4., trigger=2.):
        self.max_age, self.trigger = max_age, trigger
        self.last_tick = -1
        self.measurement = self.receipt = -1.
        self.pressure = None
        self.reference = None
        self.trail = deque(maxlen=3)
        self.history = deque(maxlen=13)
        self.alarms = []
        self.usable = self.consumed = 0
        self._reset()

    def _reset(self):
        self.sign = 0
        self.fired = False
        self.last_trend = -100.

    def tick(self, packets=()):
        """Return the current streaming state (alarm, plateau), either may be None."""
        self.last_tick += 1
        t = self.last_tick/2.
        fresh = []
        for measurement, receipt, hpa in packets:
            if not (isfinite(measurement) and isfinite(receipt) and 200<hpa<1200):
                raise ValueError('Bad clock or pressure packet')
            if receipt > t or measurement > t:
                raise ValueError('Future packet')
            if measurement <= self.measurement or t-measurement>self.max_age or t-receipt>1.5:
                continue
            fresh.append(hpa)
            self.measurement, self.receipt = measurement, receipt
        if fresh:
            self.pressure = sum(fresh)/len(fresh)
            self.consumed += len(fresh)
        if self.pressure is None or t-self.receipt>1.5 or t-self.measurement>self.max_age:
            self.trail.clear()
            self.history.clear()
            self._reset()
            return None,None
        if self.reference is None:
            self.reference = self.pressure
        self.usable += 1
        # Standard local pressure-to-height scale in m, not fitted to a walk.
        self.trail.append(8434.5*log(self.reference/self.pressure))
        z = median(self.trail)
        self.history.append((z,self.measurement))
        if not fresh or len(self.history)<13:
            return None,None
        dz = z-self.history[0][0]
        alarm = settled = None
        if abs(dz)>=1.:
            sign = 1 if dz>0 else -1
            if self.sign!=sign or t-self.last_trend>6.:
                self.sign = sign
                self.origin = self.history[0][0]
                self.fired = False
            self.last_trend = t
            if not self.fired and sign*(z-self.origin)>=self.trigger:
                self.fired = True
                alarm = Alarm(t,sign)
                self.alarms.append(alarm)
        if self.fired and self.alarms[-1].settled is None:
            last = self.alarms[-1]
            level, stamps = zip(*list(self.history)[-9:])
            if t-last.seconds>=1. and len(set(stamps))>=3 and max(level)-min(level)<=.6:
                settled = Alarm(last.seconds,last.direction,t)
                self.alarms[-1] = settled
        return alarm,settled


def replay(barometer, n_ticks, **kwargs):
    """Consume measured/receipt nanosecond pairs strictly at their arrival ticks."""
    monitor = Monitor(**kwargs)
    packets = sorted(barometer,key=lambda p:p[1])
    i = 0
    for tick in range(n_ticks):
        j = i
        while j<len(packets) and packets[j][1]<=tick*500_000_000:
            j += 1
        monitor.tick((p[0]/1e9,p[1]/1e9,p[2]) for p in packets[i:j])
        i = j
    return monitor
