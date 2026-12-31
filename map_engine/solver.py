"""Graph state, local floor estimates and the original native display solver."""

import numpy as np
from scipy.signal import lfilter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .altitude import detect, guarded
from .build import bindings
from .capture import adjust, prepare
from .fixes import points, select


def crossing_edges(g, links):
    xy = g["xy"]
    out = []
    for x, y, f, x2, y2, _, kind, paid in links:
        if kind != 1:
            continue
        a, b = complex(x, y), complex(x2, y2)
        vec = (b - a) / abs(b - a)
        mid = (a + b) * 0.5
        ids = np.flatnonzero((g["floor"] == f) & (abs(xy - mid) < 1.25))
        local = (xy[ids] - mid) * vec.conjugate()
        zone_ids = np.flatnonzero((g["floor"] == f) & (abs(xy - mid) < abs(b - a)) & (g["paid"] == paid))
        zone = g["zone"][zone_ids[abs(xy[zone_ids] - a).argmin()]]
        before = ids[(g["zone"][ids] == zone) & (abs(local.imag) < 0.34) & (local.real <= 0.05)]
        after = ids[(g["zone"][ids] != zone) & (abs(local.imag) < 0.34) & (local.real >= -0.05)]
        if not len(before) or not len(after):
            continue
        h = before[abs(xy[before] - (mid - vec * 0.21)).argmin()]
        k = after[abs(xy[after] - (mid + vec * 0.21)).argmin()]
        if abs(xy[h] - xy[k]) <= 1.25:
            out.append([h, k])
    return np.asarray(out, np.int32).reshape(-1, 2)


class Surface:
    def __init__(self, level):
        self.level = level

    def floor(self, p, start_floor):
        ref = dict(self.level)[start_floor]
        # Causal low pass after the known start. No future pressure or floor labels.
        v = 8434.5 * np.log(p[0] / p)
        h = ref + lfilter([0.50], [1.0, -0.50], v)
        ds = abs(h[:, None] - self.level[:, 1])
        ind = ds.argmin(1)
        return self.level[ind, 0], h, ds.min(1)


class Solver:
    def __init__(self, graph, data, response, course):
        self.lib = bindings()
        self.course, self.response = course, response
        self.surface = Surface(data["level"])
        self.level = dict(self.surface.level)
        self.links = data["links"]
        self.g = g = graph
        n = len(g["xy"])
        e = np.ascontiguousarray(g["edges"], np.int32)
        if (
            not n
            or not len(e)
            or e.shape[1:] != (2,)
            or e.min() < 0
            or e.max() >= n
            or not np.isfinite(g["xy"]).all()
            or any(g[k].shape != (n,) for k in ("floor", "xy", "zone", "paid"))
            or set(np.unique(g["floor"])) != set(self.level)
        ):
            raise ValueError("Invalid walk graph or floors")
        self.index = {}
        for level in self.level:
            ids = np.flatnonzero(g["floor"] == level)
            self.index[level] = (ids, cKDTree(points(g["xy"][ids])))
        nodes = []
        for row in self.links:
            a = self.closest(*row[:3])
            b = self.closest(*row[3:6])
            gate = crossing_edges(g, row[None])[0] if row[6] == 1 else [-1, -1]
            nodes.append([a, b, row[6], *gate])
        self.nodes = np.ascontiguousarray(nodes, np.int32)
        if not np.array_equal(self.nodes, data["nodes"]):
            raise ValueError("Inconsistent graph or facility endpoints for this station")

        def components(edges):
            shape = (n, n)
            net = csr_matrix((np.ones(len(edges)), edges.T), shape=shape)
            return connected_components(net, directed=False)[1]

        cc = components(e)
        cross = self.nodes[self.nodes[:, 2] == 1, 3:5]
        self.island = np.ascontiguousarray(components(np.vstack([e, cross])), np.int32)
        self.elev = np.array([self.level[f] for f in g["floor"]], np.float64)
        x = np.ascontiguousarray(np.c_[points(g["xy"]), g["floor"], cc], np.float64)
        self.handle = self.lib.create(
            n, x.ctypes.data, len(e), e.ctypes.data, len(self.nodes), self.nodes.ctypes.data
        )
        self.lag = self.lib.allocate_lag(self.handle)

    def close(self):
        if self.lag:
            self.lib.release_lag(self.lag)
            self.lag = None
        if self.handle:
            self.lib.release(self.handle)
            self.handle = None

    def closest(self, x, y, f):
        ids, tree = self.index[f]
        return ids[tree.query((x, y))[1]]

    def run(self, data, flags=3):
        data = np.ascontiguousarray(data, np.float64)
        assert self.handle and data.ndim == 2 and data.shape[1] == 12 and len(data)
        assert np.all((data[:, 8] == -1) | ((data[:, 8] >= 0) & (data[:, 8] < np.arange(len(data)))))
        start = self.closest(data[0, 2], data[0, 3], data[0, 9])
        result = np.empty((len(data), 5), np.int32)
        self.lib.infer(self.handle, len(data), start, flags, data.ctypes.data, result.ctypes.data)
        ids = result[:, 0]
        z = self.g["xy"][ids]
        floor = self.g["floor"][ids]
        assert np.all(abs(np.diff(z))[np.diff(floor) == 0] <= 1.50002)
        events = [(int(j), int(max(result[j, 1:3]))) for j in np.flatnonzero(result[:, 1:3].max(1) >= 0)]
        return z, floor, events, result

    def factors(self, t, raw, obs, p, start, net):
        filtered = select(t, raw, obs)
        base, _ = prepare(self.surface, t, raw, filtered, p, start, net)
        levels, times = detect(t, raw, p, start, self.level)
        data = base.copy()
        data[:, 8] = -1
        data[:, 9] = levels
        data[:, 10:] = 0
        arrival = np.full(len(t), -1, np.int32)
        for now, begin, end, ff, ft in times:
            assert 0 <= begin <= end <= now and begin < now
            data[now, 8] = begin
            arrival[now] = end
            motion = raw[end] - raw[begin]
            data[now, 10:] = motion.real, motion.imag
        return base, data, arrival

    def signals(self, t, raw, p, start, data, arrival, pace):
        if pace:
            data = data.copy()
            data[:, :2] = points(adjust(raw))
        cloud = self.run(data, 3)[3][:, 0]
        track = guarded(self, t, raw, p, start, data, cloud)[3]
        labels = np.ascontiguousarray(
            np.c_[cloud, track[:, 0], data[:, 9], data[:, 8], arrival], np.int32
        )
        return np.ascontiguousarray(data[:, :4], np.float64), labels, track

    def solve(self, data, labels, regularize=True):
        assert self.handle and self.lag
        n = len(data)
        assert n > 0 and data.shape == (n, 4) and labels.shape == (n, 5)
        assert np.isfinite(data).all() and data.dtype == np.float64 and data.flags.c_contiguous
        assert labels.dtype == np.int32 and labels.flags.c_contiguous
        assert labels[:, :2].min() >= 0 and labels[:, :2].max() < len(self.elev)
        use = labels[:, 3] >= 0
        assert (labels[use, 3] <= labels[use, 4]).all() and (labels[use, 4] <= np.flatnonzero(use)).all()
        out = np.empty((n, 8), np.int32)
        self.lib.guarded_lag(
            self.lag, n, data.ctypes.data, labels.ctypes.data, int(regularize), out.ctypes.data
        )
        ids, sm, lift, gate, reset, arrival, w, _ = out.T
        changed = np.flatnonzero(np.diff(self.g["floor"][ids]) != 0) + 1
        assert np.array_equal(changed, np.flatnonzero(reset))
        assert np.array_equal(changed, np.flatnonzero(lift >= 0))
        assert np.all(self.nodes[lift[changed], 0] == sm[changed - 1])
        assert np.all(self.nodes[lift[changed], 1] == ids[changed])
        assert np.all(self.g["floor"][ids] == self.g["floor"][sm])
        assert w.max() <= 60 and np.all(arrival <= np.arange(n))
        return out

    def project(self, b, est, gain, early):
        b = np.ascontiguousarray(b, "d")
        delta, z, f = est
        aim = np.array(b[:, 9], "i")
        if gain:
            target = z + delta * gain
            for level, (ids, tree) in self.index.items():
                i = np.flatnonzero((f == level) & (abs(delta * gain) > 0.24))
                if len(i):
                    aim[i] = ids[tree.query(points(target[i]))[1]]
        assert self.lag and b.shape == (len(aim), 20) and len(b)
        assert np.array_equal(self.g["floor"][aim], f)
        y = np.empty((len(b), 8), "i")
        self.lib.progress(
            self.lag,
            len(b),
            b.ctypes.data,
            aim.ctypes.data,
            self.elev.ctypes.data,
            int(early),
            y.ctypes.data,
        )
        ids, sm, lk, gate, reset, arrival, w, _ = y.T
        ff = self.g["floor"][ids]
        j = np.flatnonzero(lk >= 0)
        assert np.array_equal(np.flatnonzero(reset), j) and np.array_equal(
            j, np.flatnonzero(np.diff(ff)) + 1
        )
        assert np.array_equal(self.g["floor"][sm], ff)
        assert (self.nodes[lk[j], 0] == sm[j - 1]).all() and (self.nodes[lk[j], 1] == ids[j]).all()
        assert w.max() <= 60 and (arrival <= np.arange(len(y))).all()
        return y
