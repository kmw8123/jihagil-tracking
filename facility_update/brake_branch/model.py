"""Live signal selection. No facility table, task name, labels or destination."""
from collections import deque
from dataclasses import dataclass
from math import isfinite

import numpy as np

from ..brake_return.model import signs
from ..lift_imu_evidence.detector import Detector

NAMES = ('walk', 'vertical', 'noDoor', 'departure', 'instant', 'slow')
FREE = {1: 'anyUp', -1: 'anyDown'}


@dataclass(frozen=True)
class Change:
    up: int
    brake: int
    due: complex
    vectors: tuple


class Reduce:
    """Shorten current input without turning around or increasing its speed."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.door = self.direction = None
        self.left = 0
        self.balance = 0j

    def schedule(self, door, direction, excess):
        self.door, self.direction, self.balance = door, direction, excess
        self.left = 4

    def step(self, delta, doors):
        if not self.left:
            return delta
        if self.door is None or doors.get(self.direction) != self.door:
            self.reset()
            return delta
        released = 0j
        if abs(delta) > 1e-9:
            factor = (self.balance * delta.conjugate()).real / abs(delta)**2
            released = delta*max(0., min(1., factor))
            self.balance -= released
        self.left -= 1
        if abs(self.balance) < 1e-8 or not self.left:
            self.reset()
        return delta-released


class Select:
    def __init__(self):
        self.detector = Detector()
        self.memory = deque(maxlen=64)
        self.display = Reduce()
        self.direction = 0
        self.door = self.began = None
        self.tick = 0

    def step(self, frame, bins, doors):
        t, status, x, y = frame[:4]
        delta = complex(x,y)
        if (t != (self.tick+1)*.5 or len(bins)>2 or not isfinite(abs(delta))
                or status not in ('missing','moving','stopped') or abs(delta)>.9250001
                or (status!='moving' and delta)):
            raise ValueError('Bad clock or motion')
        _, _, veto = signs(frame,bins)
        vertical = 0j if veto else delta
        permit = dict(doors) if status!='missing' else {}
        self.memory.append((self.tick,delta-vertical,permit))
        if self.direction and permit.get(self.direction)!=self.door:
            self.direction = 0
        opened = paired = 0
        due = 0j
        if status=='missing':
            self.display.reset()
        for b in bins:
            q = self.detector.step(b)
            if q.departure:
                self.direction = 0
                self.display.reset()
                d = q.departure
                k = (self.detector.riding[0]-2)//2
                door = permit.get(d)
                if (door is not None and k>=self.memory[0][0] and
                        all(m.get(d)==door for j,_,m in self.memory if j>=k)):
                    self.direction = opened = d
                    self.door, self.began = door, k
            if q.braking and q.braking==self.direction:
                paired = self.direction
                due = sum((v for j,v,_ in self.memory if j>=self.began),0j)
                self.display.schedule(self.door,paired,due)
        if self.detector.riding is None:
            self.direction = 0
        start_only = vertical if self.direction or paired else delta
        direct = delta-due
        smooth = self.display.step(delta,permit)
        self.tick += 1
        return Change(opened,paired,due,(delta,vertical,start_only,direct,smooth))


def infer(frames,bins):
    vehicle, blind = Select(), Select()
    estimates, events, due = [], [], []
    for i,frame in enumerate(frames):
        packet = bins[i*2:i*2+2]
        truth_free = blind.step(frame,packet,{})
        a = vehicle.step(frame,packet,FREE)
        x,z,start,jump,slow = a.vectors
        if (truth_free.up or truth_free.brake or truth_free.due or
                any(q!=x for q in truth_free.vectors[2:])):
            raise AssertionError('No-map arm altered motion')
        if abs(slow)>abs(x)+1e-8 or (x*slow.conjugate()).real < -1e-8:
            raise AssertionError('Reversed or advanced')
        estimates.append((x,z,truth_free.vectors[-1],start,jump,slow))
        events.append((a.up,a.brake))
        due.append(a.due)
    return (np.asarray(estimates,dtype='<c16').reshape(-1,len(NAMES)),
            np.asarray(events,dtype='i1').reshape(-1,2),np.asarray(due,dtype='<c16'))
