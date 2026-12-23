"""One recorder-clock tick in, one JSON-safe observation out. No location history."""
from numbers import Real

import numpy as np

from stationmap import load_station
from tracking.train import xy


def _array(values, width):
    x = np.asarray(values)
    if x.ndim not in (1, 2) or x.shape[-1] != width or x.dtype.kind not in 'iuf':
        raise ValueError('Expected numeric coordinates of the specified width')
    return x.astype(np.float64, copy=False)


def _name(level):
    if level == 0:
        return 'G'
    return 'B' + str(-level) if level < 0 else str(level) + 'F'


class StationStream:
    """Adapt model [east_m, north_m, floor_number] on a 2 Hz relative clock.

    Use one instance per session. The floor index is never a height. The only
    persistent session information is the origin of the clock and tick count.
    """
    def __init__(self, station):
        self._proj = station.projection
        origin = np.asarray(station.geo['origin'], float)
        levels = np.asarray(station.geo['levels'])
        if (self._proj.station != 'gangnam' or origin.shape != (2,) or
                not np.allclose(origin, self._proj.wgs84([0., 0.]), atol=1.e-10, rtol=0.)):
            raise ValueError('Expected the original Gangnam placement')
        if (levels.ndim != 1 or not len(levels) or levels.dtype.kind not in 'iuf'
                or not np.all(np.isfinite(levels)) or np.any(levels % 1)
                or len(np.unique(levels)) != len(levels)):
            raise ValueError('Expected distinct integer map levels')
        self._levels = {int(n): _name(int(n)) for n in levels}
        self._origin = origin.copy()
        # Inverse of tracking.train.xy, not the EPSG:5186 grid itself.
        self._scale = np.array([111320.*np.cos(np.deg2rad(origin[0])), 111320.])
        self._first = None
        self._count = 0

    @classmethod
    def from_app(cls, root):
        return cls(load_station(root, 'gangnam'))

    def original_xz(self, east_north):
        """Convert one or many model [east, north] metre pairs to original [x, z]."""
        en = _array(east_north, 2)
        # Reject nonsensical offsets before applying the angular projection.
        if not np.isfinite(en).all() or np.any(abs(en) > 2.*self._proj.radius):
            raise ValueError('Outside the local coordinate frame')
        return self._proj.original_xz(self._origin + (en/self._scale)[..., ::-1])

    def model_xy(self, original_xz):
        """Return model [east, north] metre pairs. No level or elevation is inferred."""
        xz = _array(original_xz, 2)
        ll = self._proj.wgs84(xz).reshape(-1, 2)
        return xy(np.column_stack((np.zeros(len(ll)), ll)), self._origin).reshape(xz.shape)

    def tick(self, t_s, model, valid=True):
        """t_s is relative to recorder start. Missing slots must be sent with valid=False."""
        if (not isinstance(t_s, Real) or isinstance(t_s, (bool, np.bool_))
                or not 0. <= t_s < 2.**52):
            raise ValueError('Expected finite relative seconds')
        t_s = float(t_s)
        if self._first is not None and abs(t_s - (self._first + .5*self._count)) > 1.e-6:
            raise ValueError('Expected consecutive half-second ticks')
        if not isinstance(valid, (bool, np.bool_)):
            raise ValueError('Expected a Boolean validity flag')
        result = dict(t_s=t_s, valid=False, x=None, z=None, floor=None)
        if valid:
            point = _array(model, 3)
            if point.shape != (3,):
                raise ValueError('Expected one model estimate')
            if np.isfinite(point).all() and point[2] in self._levels:
                try:
                    x, z = self.original_xz(point[:2])
                except ValueError:
                    pass  # No projected position outside the station's supported range.
                else:
                    result.update(valid=True, x=float(x), z=float(z), floor=self._levels[point[2]])
        if self._first is None:
            self._first = t_s
        self._count += 1
        return result
