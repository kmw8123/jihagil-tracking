"""First-event state machine. Input contains only time and five calibrated phase scores."""
from collections import deque
import math

class PhaseGate:
    def __init__(self,choice):
        self.move,self.stop,self.repeat=choice
        self.time=-math.inf
        self.starts=[deque(),deque()]
        self.before=None
        self.sent=False

    def step(self,t,values):
        if not (math.isfinite(t) and t>=self.time and t>=0 and len(values)==5 and
                all(math.isfinite(v) and 0<=v<=1 for v in values)):
            raise ValueError('Invalid score or old clock')
        gap=t-self.time
        self.time=t
        if self.sent:
            return 0
        rise,fall,up,down=values[1:]
        for q,x,y in [(self.starts[0],rise,fall),(self.starts[1],fall,rise)]:
            while q and t-q[0]>20:
                q.popleft()
            if x>=self.move and x>y:
                q.append(t)
        sign=1 if up>=self.stop and up>down else -1 if down>=self.stop and down>up else 0
        streak=self.repeat==1 or (self.before==sign and 0<gap<=.75)
        self.before=sign
        q=self.starts[0 if sign==1 else 1]
        if sign and streak and q and q[0]<=t-1.:
            self.sent=True
            return sign
        return 0
