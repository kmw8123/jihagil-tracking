"""Chronological callbacks. No activity labels, device or future pressure metadata."""
import numpy as np
from lift_inertial.signals import require

WAIT=2.
RECENT=2.
CONFIDENCE=.90
STREAK=3
SCENARIOS=('observed','delayed','missing')
POLICIES=('pressure','immediate','wait')


class Fusion:
    """Accept device-time events in arrival order and fire elapsed decision timers."""
    def __init__(self):
        self.now=-np.inf
        self.valid=-np.inf
        self.deadline=None
        self.pending=[]
        self.results={k:[] for k in POLICIES}

    def flush(self):
        if self.pending:
            top=max(self.pending,key=lambda q:q[2])
            run=0
            last=None
            longest=0
            for i,d,s in self.pending:
                run=(run+1 if last==i-1 else 1) if d==top[1] else 0
                longest=max(longest,run)
                last=i
            if longest>=STREAK and top[2]>=CONFIDENCE:
                self.results['wait'].append((self.deadline,top[1]))
        self.deadline=None
        self.pending=[]

    def update(self,t,pressure=None,alarms=()):
        require(np.isfinite(t) and t>=0 and t>self.now,'Chronological batches required')
        self.now=t
        if self.deadline is not None and self.deadline<t:
            self.flush()
        if pressure is not None:
            valid,accepted=pressure
            require(valid in (0,1) and accepted in (-1,0,1) and (not accepted or valid),
                    'Invalid pressure update')
            if valid:
                self.valid=t
                self.pending=[]
                self.deadline=None
            if accepted:
                for k in POLICIES:
                    self.results[k].append((t,int(accepted)))
        for tick,direction,score in alarms:
            require(direction in (-1,1) and 0<=score<=1,'Invalid accelerometer event')
            if t-self.valid<=RECENT:
                continue
            self.results['immediate'].append((t,int(direction)))
            if self.deadline is None:
                self.deadline=t+WAIT
            self.pending.append((tick,int(direction),score))
        if self.deadline is not None and self.deadline<=t:
            self.flush()


def replay(pressure,events,until,scenario):
    """Advance timers only as far as the current clock. Never flush at acquisition end."""
    require(scenario in SCENARIOS and np.isfinite(until) and until>=0,'Scenario')
    delta=2. if scenario=='delayed' else 0.
    batches={}
    if scenario!='missing':
        for t,v,d in pressure:
            now=float(t+delta)
            if now>until:
                break
            if v or d:
                batches[now]=[(v,d),[]]
    for t,tick,direction,score in events:
        if t>until:
            break
        batches.setdefault(t,[None,[]])[1].append((tick,direction,score))
    detector=Fusion()
    for t in sorted(batches):
        detector.update(t,*batches[t])
    if detector.now<until:
        detector.update(until)
    return detector.results
