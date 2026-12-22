"""Causal innovation filter after either display. One state per walk."""
import numpy as np
from route_transfer.online import cap


class Screen:
    def __init__(self):
        self.latest = None
        self.level = None
        self.i = -1
        self.last = 0j

    def update(self, row, step):
        self.i += 1
        out = np.asarray(row, dtype=float).copy()
        z = complex(*row[:2])
        if not np.isfinite(z):
            return out
        if self.latest == self.i-1 and self.level == row[2] and np.isfinite(step):
            prior = self.last+cap(step, 1.5)
            z += cap(.60*(prior-z), 2.)
        if self.latest is not None:
            z = self.last+cap(z-self.last, 1.5*(self.i-self.latest))
        self.latest, self.last, self.level = self.i, z, row[2]
        out[:2] = z.real, z.imag
        return out


def render(view, v):
    state = Screen()
    return np.asarray([state.update(x, d) for x, d in zip(view, v, strict=True)])
