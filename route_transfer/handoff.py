"""One-tick floor display. Supply only a consensus near the current display."""
from math import isfinite


class FloorDisplay:
    def __init__(self,enabled=True):
        self.enabled=enabled
        self.clear()

    def clear(self):
        self.shown=self.pending=self.near=None
        self.age=self.wait=0

    def update(self,level,nearby=None):
        if level is None:
            self.clear()
            return None
        if not isfinite(level) or (nearby is not None and not isfinite(nearby)):
            raise ValueError('Expected a valid floor or None')
        if not self.enabled:
            return level
        if nearby is None:
            self.age+=1
        else:
            self.near=nearby
            self.age=0
        if self.shown is None or abs(level-self.shown)!=1:
            self.shown=level
            self.pending=None
        else:
            if level!=self.pending:
                self.pending=level
                self.wait=0
            if self.near==self.shown and self.age<=4 and self.wait<20:
                self.wait+=1
            else:
                self.shown=level
                self.pending=None
        return self.shown
