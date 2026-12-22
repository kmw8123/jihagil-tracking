"""Display-only hysteresis, never edits the underlying route tracker."""
import numpy as np


class FloorDisplay:
    """Two equal half-second readings confirm a change on a pressure-equipped trace."""

    def __init__(self,pressure):
        self.enabled=bool(pressure)
        self.last=None
        self.shown=None

    def update(self,level):
        if not self.enabled or not np.isfinite(level):
            self.last=self.shown=None
            return level
        if self.last is None or level==self.last:
            self.shown=level
        self.last=level
        return self.shown

    def screen(self,state):
        display=np.array(state,float,copy=True)
        if display.shape!=(3,):raise ValueError('Expected x, y, and floor')
        display[2]=self.update(display[2])
        return display
