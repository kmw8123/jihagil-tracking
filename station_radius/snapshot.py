"""One independent Wi-Fi scan at a known site. No network, logs or retained queries."""
from collections.abc import Mapping
from hashlib import blake2b
from numbers import Real

import numpy as np

from . import SITES, network, read


def _value(v):
    return isinstance(v, Real) and not isinstance(v, (bool, np.bool_)) and -1.e6 <= v <= 1.e6


def _validate(net):
    n, points, cells = len(net['slots']), len(net['points']), len(net['centres'])
    shapes = dict(slots=(n,), points=(points, 3), centres=(cells, 3), kernel=(points, cells),
                  A=(n+3, 128), b=(128,), B=(128, 80), c=(80,), C=(80, cells), d=(cells,))
    if not 2 <= n <= 384 or not 1 <= cells <= points:
        raise ValueError('Invalid station dimensions')
    if set(net) != set(shapes):
        raise ValueError('Incomplete parameters')
    for k, shape in shapes.items():
        x = net[k]
        kind = 'iu' if k == 'slots' else 'f'
        if x.shape != shape or x.dtype.kind not in kind or not np.isfinite(x).all():
            raise ValueError('Invalid parameter')
    if min(net['slots']) < 0 or len(np.unique(net['slots'])) != n:
        raise ValueError('Bad radio slots')
    for x in (net['centres'], net['points']):
        if x.dtype != np.float64 or (x[:, 0] < 0).any() or (x[:, 0] % 1 != 0).any():
            raise ValueError('Expected float64 map and discrete zones')
    atlas, _ = network.basis(net['points'])
    for k in ('centres', 'kernel'):
        if not np.array_equal(net[k], atlas[k]):
            raise ValueError('Inconsistent station geometry')


class SnapshotLocator:
    """Predict a radius-selected position and rank zones by summed posterior."""
    def __init__(self, net, salt, hashes):
        _validate(net)
        if (not isinstance(salt, bytes) or len(salt) != 32 or hashes.dtype != np.dtype('V16')
                or hashes.shape != (len(net['slots']),) or len(np.unique(hashes)) != len(hashes)):
            raise ValueError('Invalid station radio dictionary')
        self._net, self._salt = net, salt
        self._slots = {k.tobytes(): j for j, k in enumerate(hashes)}
        self._zones, inv = np.unique(net['centres'][:, 0], return_inverse=True)
        self._codes = np.eye(len(self._zones), dtype='f')[inv.ravel()]

    @classmethod
    def load(cls, site):
        if site not in SITES:
            raise ValueError('Unknown station')
        from . import assess, fit
        from uah_trial.verify import digest
        label = site+'-day'
        report = read(label)
        path = fit.LOCAL/(label+'.npz')
        if (read(site+'-comparison')['source'] != assess.source(site)
                or report['source'] != fit.source() or report['choice'] != assess.chosen(report)
                or digest(path) != report['weights']):
            raise ValueError('Frozen station selection changed')
        with np.load(path, allow_pickle=False) as params:
            net = dict(params)
        with np.load(fit.regions.ROOT/(site+'.npz'), allow_pickle=False) as data:
            return cls(net, data['salt'].tobytes(), data['ap_digest'][net['slots']])

    def features(self, rssi_dbm, geomag_ut=None):
        x = np.zeros((1, len(self._slots)+1), dtype='f')
        if isinstance(rssi_dbm, Mapping):
            for ap, v in rssi_dbm.items():
                if not isinstance(ap, str) or not _value(v) or not -120 <= v < 0:
                    continue
                name = ap.strip().lower()
                if not name or not name.isascii():
                    continue
                slot = self._slots.get(blake2b(name.encode(), key=self._salt, digest_size=16).digest())
                if slot is not None:
                    x[0, slot] = max(x[0, slot], np.float32(v)+np.float32(104.))
        if (isinstance(geomag_ut, (list, tuple, np.ndarray)) and (not isinstance(geomag_ut, np.ndarray) or geomag_ut.ndim == 1)
                and len(geomag_ut) == 3
                and all(_value(v) for v in geomag_ut)):
            magnitude = np.linalg.norm(np.asarray(geomag_ut, dtype='f')[None], axis=1)[0]
            if 1. < magnitude < 5000.:
                x[0, -1] = magnitude
        return x

    def locate(self, rssi_dbm, geomag_ut=None):
        """BSSID to dBm and optional magnetic XYZ in µT. None means no estimate."""
        x = self.features(rssi_dbm, geomag_ut)
        if np.count_nonzero(x[0, :-1] > 7.) < 2:
            return None
        p = network.forward(network.transform(x), self._net)[-1]
        mass = (p @ self._codes)[0]
        top = np.argsort(-mass, kind='stable')[:3]
        point = network.decode(self._net, p)[0]
        if not np.isfinite(point).all() or not np.isfinite(mass).all():
            return None
        return dict(zone_index=int(point[0]), grid_xy=point[1:].tolist(), floor=None,
                    candidates=[dict(zone_index=int(self._zones[i]), mass=float(mass[i]))
                                for i in top])
