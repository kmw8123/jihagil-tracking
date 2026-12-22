"""Screen-side filtering with the same underlying path candidates."""
import numpy as np
from route_transfer.online import cap


class Offset:
    def __init__(self):
        self.level = self.last = None
        self.rate = 0j

    def tick(self,view,delta):
        out = np.array(view,copy=True)
        if not np.isfinite(out).all():
            self.__init__()
            return out
        z = complex(*view[:2])
        if self.last is None:
            self.last = z
        elif self.level!=view[2]:
            self.rate = 0j
            self.last += cap(z-self.last,1.5)
        else:
            # Smooth only corrections relative to current inertial motion.
            # A deliberate reversal seen by the IMU still changes heading.
            demand = z-self.last-delta
            drive = cap(demand*.31,.84)
            self.rate = .53*self.rate+.47*drive
            self.last += cap(delta+self.rate,1.5)
        self.level = view[2]
        out[:2] = self.last.real,self.last.imag
        return out


def render(view,v):
    s = Offset()
    return np.asarray([s.tick(row,d) for row,d in zip(view,v,strict=True)])
