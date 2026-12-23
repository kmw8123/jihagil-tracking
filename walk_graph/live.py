"""Half-second display updates. Upstream estimates, no sensor access or truth input."""
from collections import deque
import math
from route_transfer.online import cap,dot


def retention(delta,votes,mean,a,b,peak):
    signal=abs(delta)**2
    if not signal:
        return 0.
    noise=sum(abs(z-mean)**2 for z in votes)/len(votes)
    noise+=abs((a-b)*.5)**2+abs(peak-(a+b)*.5)**2
    return signal/(noise+signal)


class Fusion:
    def __init__(self,attenuate=False):
        self.attenuate=attenuate
        self.history=deque(maxlen=10)
        self.shown=self.level=self.t=None
        self.gap=0
        self.v=self.u=self.offset=0j

    def tick(self,t,frame):
        if not math.isfinite(t) or (self.t is not None and abs(t-self.t-.5)>1.e-7):
            raise ValueError('Expected 0.5s intervals')
        if frame is not None:
            point,level,step,a,b,peak,q=frame
            if (not all(math.isfinite(abs(z)) for z in (point,level,step,a,b,peak,q))
                    or int(level)!=level or not 0<=q<=1.00001):
                raise ValueError('Invalid observation')
        self.t=t
        self.gap+=1
        if frame is None or level!=self.level:
            self.u=self.v=self.offset=0j
            self.history.clear()
            self.level=None if frame is None else level
        if frame is None:
            return None
        self.u+=step
        target=.5*(a+b)
        valid=abs(a-b)<4. and abs(peak-target)<5. and q>.10
        residual=target-self.u
        self.history.append((residual,valid))
        votes=[r for r,ok in self.history if ok and abs(r-residual)<3.5]
        error=abs(point-target)
        need=3 if error<7. else (5 if error<16. else 7)
        goal=0j
        if valid and len(votes)>=need:
            mean=sum(votes)/len(votes)
            delta=mean+self.u-point
            goal=cap(delta,38.)*(.34 if error<5. else .87)
            if self.attenuate:
                goal*=retention(delta,votes,mean,a,b,peak)
        self.offset+=cap(.30*(goal-self.offset),.8)
        if not goal and abs(self.offset)<.01:
            self.offset=0j
        if self.shown is None:
            self.shown=point
        d=point+self.offset-self.shown
        if self.offset and dot(self.v,d)<-.25*abs(self.v)*abs(d) and (
                abs(step)<.15 or dot(d,step)<.5*abs(step)*abs(d)):
            d=.22*d+.3*self.v+.30*step
        self.v=cap(d,self.gap*1.5)
        self.shown+=self.v
        self.gap=0
        return self.shown
