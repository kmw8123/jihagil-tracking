"""Local geometry from one site's training walks. No file or query-label access."""
import numpy as np
from scipy.spatial import cKDTree
from sequence_match.samples import anchors


NEIGHBORS = 8
WIDTH = 6
LIMIT = 20.


def xy(z):
    return np.column_stack((z.real, z.imag))


def index(z):
    return cKDTree(xy(z)) if len(z) else None


class _Level:
    def __init__(self, points, walks, markers, midpoints, directions):
        self.points = index(points)
        self.walks = walks
        self.markers = index(np.unique(markers))
        self.arcs = index(midpoints)
        self.directions = directions

    def query(self, z, heading):
        q = xy(z)
        out = np.zeros((len(z), WIDTH), dtype=np.float32)
        out[:, :3] = LIMIT
        if self.points is not None:
            k = min(NEIGHBORS, self.points.n)
            d, j = self.points.query(q, k=np.arange(1, k+1))
            out[:, 0] = np.minimum(d[:, 0], LIMIT)
            # At most one vote per walk, regardless of pauses or repeated visits.
            ids = np.sort(np.where(d <= 3., self.walks[j], -1), axis=1)
            out[:, 5] = (np.diff(ids, axis=1, prepend=-1) > 0).sum(1) / NEIGHBORS
        if self.markers is not None:
            out[:, 1] = np.minimum(self.markers.query(q)[0], LIMIT)
        if self.arcs is not None:
            k = min(NEIGHBORS, self.arcs.n)
            d, j = self.arcs.query(q, k=np.arange(1, k+1))
            out[:, 2] = np.minimum(d[:, 0], LIMIT)
            size = np.abs(heading)
            unit = np.divide(heading, size, out=np.zeros_like(heading), where=size > 0)
            cosine = np.abs((self.directions[j] * unit[:, None].conj()).real).clip(max=1.)
            out[:, 3] = np.max(cosine * (d <= 3.), axis=1)
            out[:, 4] = np.max(cosine * (d <= 6.) * np.exp(-d*d/18.), axis=1)
        return out


class Survey:
    """Same-floor support, built separately for each reference split.

    The first three columns are distances in metres to reliable survey points,
    observed markers (including departure), and moving segment midpoints.
    All three saturate at 20 m. The next two columns use the eight nearest arc
    midpoints: best bidirectional heading cosine within 3 m and best cosine
    weighted by a 3 m Gaussian within 6 m. Missing heading gives zero. The last
    column counts distinct walks among the eight nearest reliable points within
    3 m, scaled by 1/8. Missing floors have zero evidence.
    """
    def __init__(self, rows):
        blocks = []
        for walk, row in enumerate(rows):
            if 'mark' not in row or 'z' not in row:
                raise ValueError('Use training surveys with measured markers')
            a = anchors(row)
            z, f = a['z'], a['floor']
            ok = a['ok'] & (a['error'] <= 2.)
            # Filter pairs in original tick order, before gathering by floor.
            # Dropped or unreliable intervals must never become implied arcs.
            step = np.diff(z)
            length = np.abs(step)
            linked = (ok[:-1] & ok[1:] & (f[:-1] == f[1:]) &
                      np.isclose(np.diff(row['t']), .5, rtol=0, atol=1.e-6) &
                      (length >= .1) & (length <= 2.5))
            mid = z[:-1][linked] + .5*step[linked]
            direction = step[linked] / length[linked]
            blocks.append((z[ok], f[ok], np.full(ok.sum(), walk, dtype=np.int32),
                           row['z'], row['mark'][:, 3], mid, f[:-1][linked], direction))
        self.levels = {}
        if blocks:
            z, f, w, m, mf, mid, af, unit = map(np.concatenate, zip(*blocks))
            for floor in np.unique(mf):
                here, arcs = f == floor, af == floor
                self.levels[floor] = _Level(z[here], w[here], m[mf == floor],
                                             mid[arcs], unit[arcs])

    def describe(self, points, floors, heading):
        z = np.asarray(points, dtype=np.complex128)
        f = np.asarray(floors)
        h = np.asarray(heading, dtype=np.complex128)
        if (z.ndim != 1 or f.shape != z.shape or h.shape != z.shape or
                np.iscomplexobj(f) or not all(np.isfinite(a).all() for a in (z, f, h))):
            raise ValueError('Expected aligned finite vectors and real floors')
        out = np.zeros((len(z), WIDTH), dtype=np.float32)
        out[:, :3] = LIMIT
        for floor in np.unique(f):
            bank = self.levels.get(floor)
            if bank is None:
                continue
            ids = np.flatnonzero(f == floor)
            for start in range(0, len(ids), 32768):
                ix = ids[start:start+32768]
                out[ix] = bank.query(z[ix], h[ix])
        return out
