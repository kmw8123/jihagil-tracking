"""2 Hz causal graph projection. Only the synthetic example needs map_core."""
import argparse
from collections import defaultdict
from dataclasses import dataclass
from heapq import heappop, heappush
import json
import math
from pathlib import Path


VERTICAL = {"stairs", "escalator", "lift"}
EPS = 1e-8


@dataclass(frozen=True)
class Point:
    xy: complex
    z: float
    level: str
    paid: bool


class Graph:
    """Only explicit endpoint IDs connect. No inferred links between close XYs."""
    def __init__(self, data):
        self.points, self.adj = {}, defaultdict(dict)
        self.corridors = defaultdict(set)
        self.lanes = defaultdict(set)
        for key, row in data["nodes"].items():
            x, y, z, level, paid = row
            if (not isinstance(key, str) or not key or key.startswith("@")
                    or not isinstance(level, str) or not level or level.startswith("@")
                    or not isinstance(paid, bool) or not all(math.isfinite(v) for v in (x, y, z))):
                raise ValueError("invalid node")
            self.points[key] = Point(complex(x, y), z, level, paid)
        if not self.points:
            raise ValueError("empty graph")
        self.chains = []
        for j, row in enumerate(data["edges"]):
            a, b, kind, corridor, reverse = row
            if (a not in self.points or b not in self.points or not isinstance(reverse, bool)
                    or not isinstance(corridor, str) or not corridor or kind not in VERTICAL | {"walk", "gate"}):
                raise ValueError("invalid edge")
            u, v = self.points[a], self.points[b]
            length = math.hypot(abs(u.xy-v.xy), u.z-v.z)
            if (not 0 < length <= 1000 or (u.paid != v.paid) != (kind == "gate")
                    or (u.level != v.level) != (kind in VERTICAL)
                    or (u.z != v.z) != (kind in VERTICAL)):
                raise ValueError("invalid length, paid boundary or level change")
            n = math.ceil(length/.5)
            chain = [a]
            for k in range(1, n):
                key = f"@{j}/{k}"
                f = k/n
                self.points[key] = Point(u.xy+f*(v.xy-u.xy), u.z+f*(v.z-u.z),
                                         f"@{j}" if kind in VERTICAL else u.level,
                                         u.paid if f < .5 else v.paid)
                chain.append(key)
            chain.append(b)
            self.chains.append(chain)
            for key in chain:
                self.corridors[key].add(corridor)
            for left, right in zip(chain, chain[1:]):
                pairs = [(left,right),(right,left)] if reverse else [(left,right)]
                for i, h in pairs:
                    if h in self.adj[i]:
                        raise ValueError("duplicate directed segment")
                    self.adj[i][h] = (length/n, kind)
                    self.lanes[frozenset((i, h))].add(corridor)

    def distances(self, start, *, flat=False, bound=math.inf, elevation=None):
        """Directed shortest paths. Unbounded queries measure horizontal reach."""
        dist, previous, queue = {start: 0.}, {}, [(0., start)]
        while queue:
            d, i = heappop(queue)
            if d > dist[i]:
                continue
            u = self.points[i]
            for h, (length, kind) in self.adj.get(i, {}).items():
                v = self.points[h]
                if kind in VERTICAL:
                    if flat:
                        continue
                    if math.isfinite(bound):
                        # Live climb requires observed height in the direction of travel.
                        if elevation is None or (elevation-u.z)*math.copysign(1., v.z-u.z) < .12:
                            continue
                nd = d + (length if math.isfinite(bound) else abs(v.xy-u.xy))
                if nd <= bound+EPS and nd < dist.get(h, math.inf):
                    dist[h], previous[h] = nd, i
                    heappush(queue, (nd, h))
        return dist, previous


def project(graph, start, guide, raw, height=None):
    """Return displayed node IDs and all intermediate graph vertices per tick."""
    n = len(guide)
    if height is None:
        height = [None]*n
    if start not in graph.points or not n or len(raw) != n or len(height) != n:
        raise ValueError("start or clock")
    if any(not math.isfinite(abs(z)) for seq in (guide, raw) for z in seq):
        raise ValueError("nonfinite motion")
    origin = graph.points[start]
    global_d, _ = graph.distances(start)
    local_d, _ = graph.distances(start, flat=True)
    anchor, landing, trip, landed = start, 0, 0., 0.
    live, still = start, 0
    ids, traces = [live], [[live]]
    for t in range(1, n):
        step = abs(raw[t]-raw[t-1])
        trip += min(1.5, step)
        still = still+1 if step < .005 else 0
        walked = trip-landed
        gcap = max(global_d[anchor], min(1.5*t, 1.1*trip+2.4+.41*math.sqrt(trip)))
        lcap = min(1.5*(t-landing), 1.1*walked+1.5+.35*math.sqrt(walked))
        z = height[t]
        elevation = None if z is None or not math.isfinite(z) else origin.z+z
        dist, prev = graph.distances(live, bound=1.5, elevation=elevation)
        current = graph.points[live]
        best, objective = live, math.inf
        for k, d in dist.items():
            p = graph.points[k]
            if k != live:
                if global_d[k] > gcap+EPS:
                    continue
                if p.level == graph.points[anchor].level and local_d.get(k, math.inf) > lcap+EPS:
                    continue
                if still >= 2 and current.level == p.level and current.z == p.z:
                    continue
            cost = abs(p.xy-guide[t]) + .04*d
            if elevation is not None:
                cost += 1.4*abs(p.z-elevation)
            if cost < objective:
                best, objective = k, cost
        path = [best]
        while path[-1] != live:
            path.append(prev[path[-1]])
        path.reverse()
        for a, b in zip(path, path[1:]):
            if graph.adj[a][b][1] in VERTICAL and not graph.points[b].level.startswith("@"):
                anchor, landing, landed = b, t, trip
                local_d, _ = graph.distances(anchor, flat=True)
        live = best
        ids.append(live)
        traces.append(path)
    return ids, traces


def score(graph, ids, reference):
    """Offline only. Same corridor and zone, undirected centerline distance <= 3m."""
    if len(ids) != len(reference) or len(ids) < 2:
        raise ValueError("different lengths or no scored ticks")
    hits = radial = same = missing = 0
    neighbors = defaultdict(dict)
    for a, row in graph.adj.items():
        for b, (length, _) in row.items():
            neighbors[a][b] = neighbors[b][a] = length
    for a,b in zip(ids[1:], reference[1:]):
        if a is None or b is None:
            missing += 1
            continue
        u,v = graph.points[a],graph.points[b]
        if u.level != v.level:
            continue
        same += 1
        radial += int(abs(u.xy-v.xy) <= 3.+EPS)
        if u.paid != v.paid:
            continue
        ok = a == b
        for lane in graph.corridors[a] & graph.corridors[b]:
            q, seen = [(0., a)], set()
            while q:
                d, i = heappop(q)
                if i in seen:
                    continue
                if i == b:
                    ok = True
                    break
                seen.add(i)
                for j, w in neighbors[i].items():
                    p = graph.points[j]
                    if (d+w <= 3.+EPS and p.paid == v.paid and p.level == v.level
                            and lane in graph.lanes[frozenset((i, j))] and j not in seen):
                        heappush(q, (d+w,j))
            if ok:
                break
        hits += int(ok)
    count = len(ids)-1
    return dict(ticks=count, missing=missing, same_level=same, radial3=radial,
                corridor3=hits, corridor3_rate=hits/count)


def toy():
    # Offset parallel hallway behind a wall and a different floor above it.
    return dict(nodes={
        "a":[0,0,0,"L0",False], "b":[8,0,0,"L0",False],
        "c":[9,0,0,"L0",True], "d":[11,0,0,"L0",True],
        "e":[14,0,4,"L1",True], "f":[19,0,4,"L1",True],
        "g":[-2,1.5,0,"L0",False], "h":[12,1.5,0,"L0",False],
        "i":[11,0,4,"L1",True],
    }, edges=[
        ["a","b","walk","west",True], ["b","c","gate","gate",False],
        ["c","d","walk","east",True], ["d","e","stairs","steps",True],
        ["e","f","walk","upper",True], ["g","h","walk","parallel",True],
        ["i","e","walk","upper",True],
    ])


def demo(site):
    import numpy as np
    from map_core import guide, load_weights, observe
    g = Graph(toy())
    # The simulator alone sees the reference. No destination enters inference.
    ref = ["a"] + [i for chain in g.chains[:5] for i in chain[1:]]
    xy = np.array([g.points[k].xy for k in ref])
    t = np.arange(len(xy))
    raw = xy*.97 + .04j*np.sin(t)
    height = np.array([g.points[k].z for k in ref])+.03*np.sin(.7*t)
    steps = np.diff(np.floor(.77*t), prepend=0)
    ix = np.arange(5, len(t), 6)
    fixes = dict(index=ix, z=xy[ix]+1.5j, acc=np.full(len(ix),4.))
    weights = load_weights(site)
    gait, accepted, _ = observe(raw, steps, fixes, weights)
    updates = dict(zip(accepted["index"], accepted["z"]))
    base, shift = raw.copy(), 0j
    for i, p in enumerate(raw):
        if i in updates:
            shift = .7*shift + .3*(updates[i]-p)
        base[i] += shift
    target = guide(raw, base, gait["speed"], weights[2])
    ids, paths = project(g, "a", target, raw, height)
    events = [(t, g.adj[a][b][1]) for t, path in enumerate(paths)
              for a,b in zip(path, path[1:]) if g.points[a].paid != g.points[b].paid
              or (g.points[a].level != g.points[b].level and not g.points[b].level.startswith("@"))]
    return dict(synthetic=True, fold=site, events=events, last=ids[-1], **score(g, ids, ref))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--site", choices=["gangnam","ddp","wangsimni"], default="ddp")
    p.add_argument("--input", type=Path, help="Custom graph and 2 Hz observations as JSON")
    args = p.parse_args()
    if not args.input:
        result = demo(args.site)
    else:
        data = json.loads(args.input.read_text(encoding="utf-8-sig"))
        g = Graph(data)
        ids, paths = project(g, data["start"], [complex(*p) for p in data["guide"]],
                             [complex(*p) for p in data["raw"]], data.get("height"))
        result = dict(ids=ids, paths=paths, xyz=[[g.points[i].xy.real, g.points[i].xy.imag,
                                                g.points[i].z] for i in ids])
        if "reference" in data:
            result["metrics"] = score(g, ids, data["reference"])
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
