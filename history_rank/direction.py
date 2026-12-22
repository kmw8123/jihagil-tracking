"""Live attenuation of a display reversal unsupported by inertial movement."""
import numpy as np
from route_transfer.online import dot, cap


class Screen:
    def __init__(self):
        self.i = -1
        self.latest = self.level = None
        self.last = self.velocity = self.trend = 0j

    def update(self, row, step):
        self.i += 1
        out = np.asarray(row, dtype=float).copy()
        z = complex(*row[:2])
        if not np.isfinite(z):
            return out
        if self.latest == self.i-1 and self.level == row[2] and np.isfinite(step):
            move = z-self.last
            backwards = (dot(self.velocity, move) < 0. or dot(self.trend, move) < 0.)
            if backwards and (abs(step) < .12 or dot(step, move) < 0.):
                z -= cap(.7*move, 1.2)
            z = self.last+cap(z-self.last, 1.5)
            self.velocity = z-self.last
            self.trend = .72*self.trend+.28*self.velocity
        else:
            self.velocity = self.trend = 0j
            if self.latest is not None:
                z = self.last+cap(z-self.last, 1.5*(self.i-self.latest))
        self.latest, self.last, self.level = self.i, z, row[2]
        out[:2] = z.real, z.imag
        return out


def render(view, v):
    state = Screen()
    return np.asarray([state.update(x, d) for x, d in zip(view, v, strict=True)])
