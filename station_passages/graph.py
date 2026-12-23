"""Distance on registered lines. Never return a replacement position or a route."""
from collections import defaultdict
from dataclasses import dataclass
from heapq import heappush, heappop
from math import dist, hypot, floor, isfinite
from numbers import Real

import numpy as np


@dataclass(frozen=True)
class Passage:
    """An edge between stable node IDs. Points are (east, north, map height)."""
    a: object
    b: object
    start: int
    end: int
    points: tuple
    kind: str = 'walk'
    both: bool = True
    via_ids: tuple = ()

    @property
    def length(self):
        return sum(dist(a, b) for a, b in zip(self.points, self.points[1:]))


@dataclass(frozen=True)
class Result:
    status: str
    reason: str
    distance_m: float | None = None
    gates: int | None = None
    transitions: int | None = None

    @property
    def possible(self):
        return {'possible': True, 'blocked': False, 'unknown': None}[self.status]


def _number(x):
    return isinstance(x, Real) and not isinstance(x, (bool, np.bool_)) and isfinite(x)


def _level(x):
    return _number(x) and int(x) == x


def _point(p):
    try:
        x, y, level = p
    except (ValueError, TypeError):
        return None
    if _number(x) and _number(y) and _level(level):
        return float(x), float(y), int(level)
    return None


class PassageMap:
    """Retain edge direction and node identity. Geometric crossings are never junctions."""
    def __init__(self, lines):
        self._nodes = {}
        self._positions = []
        self._adj = defaultdict(set)
        self._index = defaultdict(set)
        self._levels = set()
        self._aliases = {}
        for line in lines:
            self._add(line)
        if not self._nodes:
            raise ValueError('Empty graph')

    @classmethod
    def from_app(cls, root, station_id):
        from .assets import read_lines
        return cls(read_lines(root, station_id)[0])

    def _node(self, key, p, level):
        idx = self._nodes.get(key)
        if idx is None:
            idx = self._nodes[key] = len(self._positions)
            self._positions.append((p, level))
            self._levels.add(level)
            self._index[level, floor(p[0]), floor(p[1])].add((idx, idx))
        elif self._positions[idx] != (p, level):
            raise ValueError('One registered node used at different locations')
        return idx

    def _add(self, line):
        flat = line.kind in ('walk', 'gate')
        if (line.a == line.b or len(line.points) < 2 or not _level(line.start)
                or not _level(line.end) or not isinstance(line.both, bool)
                or (flat and line.start != line.end)
                or (not flat and line.kind not in ('stairs', 'elevator', 'escalator', 'grade', 'join'))
                or (line.kind == 'join' and line.start != line.end)
                or (line.via_ids and (line.kind != 'walk' or len(line.via_ids) != len(line.points)-2))):
            raise ValueError('Invalid station edge')
        if any(len(p) != 3 or not all(map(_number, p)) for p in line.points):
            raise ValueError('Invalid edge geometry')
        p = [tuple(map(float, row)) for row in line.points]
        a = self._node(line.a, p[0], line.start)
        b = self._node(line.b, p[-1], line.end)
        if not flat:
            if line.kind == 'join':
                if (not line.both or len(p) != 2 or dist(p[0][:2], p[1][:2]) > .00101
                        or abs(p[0][2]-p[1][2]) > .05 or a in self._aliases):
                    raise ValueError('Invalid rounding link')
                self._aliases[a] = b
            # No horizontal attachment at an intermediate point of a stair, lift or grade.
            self._arc(a, b, line.length, line)
            return
        keys = line.via_ids or [object() for _ in p[1:-1]]
        mid = [self._node(k, v, line.start) for k, v in zip(keys, p[1:-1])]
        if line.kind == 'gate' and mid:
            raise ValueError('A gate must be a single span')
        for u, v in zip([a, *mid], [*mid, b]):
            x, y, _ = self._positions[u][0]
            r, s, _ = self._positions[v][0]
            if x == r and y == s:
                raise ValueError('Vertical span on a horizontal line')
            self._arc(u, v, dist(self._positions[u][0], self._positions[v][0]), line)
            # Bucket candidates by metre. The check still uses exact segment geometry.
            for ix in range(floor(min(x, r)), floor(max(x, r))+1):
                for iy in range(floor(min(y, s)), floor(max(y, s))+1):
                    self._index[line.start, ix, iy].add((min(u, v), max(u, v)))

    def _arc(self, u, v, length, line):
        if length <= 0 or not isfinite(length):
            raise ValueError('Invalid length')
        attrs = length, int(line.kind == 'gate'), int(line.start != line.end)
        self._adj[u].add((v, *attrs))
        if line.both:
            self._adj[v].add((u, *attrs))

    def _locations(self, p, tolerance):
        x, y, level = p
        candidates = set()
        for ix in range(floor(x-tolerance), floor(x+tolerance)+1):
            for iy in range(floor(y-tolerance), floor(y+tolerance)+1):
                candidates.update(self._index.get((level, ix, iy), ()))
        matches = {}
        for u, v in candidates:
            a, b = self._positions[u][0], self._positions[v][0]
            if u == v:
                error = hypot(x-a[0], y-a[1])
                if error <= tolerance:
                    matches[u, u] = (0., error)
                continue
            dx, dy = b[0]-a[0], b[1]-a[1]
            t = ((x-a[0])*dx + (y-a[1])*dy)/(dx*dx+dy*dy)
            if not 0 < t < 1:
                continue
            error = hypot(x-a[0]-t*dx, y-a[1]-t*dy)
            if error <= tolerance:
                # Numeric round-trip differences at a junction are one and the same node.
                if min(t, 1-t)*hypot(dx, dy) <= 1.e-6 and min(
                        hypot(x-a[0], y-a[1]), hypot(x-b[0], y-b[1])) <= tolerance:
                    continue
                matches[u, v] = (t, error)
        # Two registrations of one landing are not two independent corridors.
        for u, v in tuple(matches):
            alias = self._aliases.get(u)
            if u == v and (alias, alias) in matches:
                del matches[u, u]
        return matches

    def _along(self, uv, start, end):
        u, v = uv if end >= start else uv[::-1]
        for j, length, gate, step in self._adj.get(u, ()):
            if j == v and not step:
                yield abs(end-start)*length, gate if end != start else 0, 0

    def _options(self, uv, t, forward):
        if uv[0] == uv[1]:
            yield uv[0], 0., 0
        else:
            for stop, node in enumerate(uv):
                for length, gate, _ in self._along(uv, *((t, stop) if forward else (stop, t))):
                    yield node, length, gate

    def _shortest(self, a, b, same_floor):
        (u, (t, da)), = a.items()
        (v, (r, db)), = b.items()
        best = (float('inf'), 0, 0)
        if u == v and u[0] != u[1]:
            best = min(self._along(u, t, r), default=best)
        goals = defaultdict(list)
        for j, d, g in self._options(v, r, False):
            goals[j].append((d, g))
        queue = []
        seen = set()
        for i, d, g in self._options(u, t, True):
            heappush(queue, (d, g, 0, i))
        while queue:
            d, g, changes, i = heappop(queue)
            if d > best[0]:
                break
            if i in seen:
                continue
            seen.add(i)
            for extra, gate in goals.get(i, ()):
                best = min(best, (d+extra, g+gate, changes))
            for j, cost, gate, step in self._adj.get(i, ()):
                if j not in seen and not (same_floor and step):
                    heappush(queue, (d+cost, g+gate, changes+step, j))
        return best[0]+da+db, best[1], best[2]

    def check(self, start, end, budget_m, *, tolerance_m=1.e-7):
        """Model EN metres and integer floor. Unknown is neither a pass nor proof of a wall."""
        if (not _number(budget_m) or budget_m < 0 or not _number(tolerance_m)
                or not 0 <= tolerance_m <= 1.):
            raise ValueError('Invalid metre budget or horizontal tolerance')
        left, right = _point(start), _point(end)
        if left is None or right is None:
            return Result('unknown', 'invalid_fix')
        if left[2] not in self._levels or right[2] not in self._levels:
            return Result('unknown', 'unmapped_level')
        a, b = self._locations(left, tolerance_m), self._locations(right, tolerance_m)
        if not a or not b:
            return Result('unknown', 'off_network')
        if len(a) != 1 or len(b) != 1:
            return Result('unknown', 'ambiguous')
        d, gates, changes = self._shortest(a, b, left[2] == right[2])
        if not isfinite(d):
            return Result('unknown', 'unlinked')
        if d > budget_m + 1.e-8:
            return Result('blocked', 'over_budget', d, gates, changes)
        return Result('possible', 'registered', d, gates, changes)
