"""Load a local Jihagil checkout as a sparse, positive 3-D map prior.

Input is the complete static walking graph, never a selected itinerary, a
recorded trajectory, a test label or a target station. No data is exported.
"""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import json
import re

import numpy as np

from .projection import Projection, read_projection


def _floor(f):
    if f == "G":
        return 0
    if re.fullmatch(r"B[1-9]\d*", f):
        return -int(f[1:])
    if re.fullmatch(r"[1-9]\d*F", f):
        return int(f[:-1])
    raise ValueError("Unsupported floor in map: "+str(f))


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _gangnam(root, proj):
    base = _read(root/"public/position-lab-map.json")
    ref = base["georeference"]
    if base["coordinate_space"] != "gangnam-smap-original" or ref["crs"] != "EPSG:5186":
        raise ValueError("Unexpected Gangnam map coordinate space")
    if (ref["originE"], ref["originN"], ref["beta"], ref["scopeRadius"]) != (
            proj.east, proj.north, proj.beta, proj.radius):
        raise ValueError("Gangnam static map and placement differ")
    layers = base["floor_heights"]
    nodes = [(n["id"], n["position"], n["level"]) for n in base["nodes"]]
    paths = [p["path_xyz"] for p in base["walk_segments"]]
    paths.extend(p["path_xyz"] for p in base["connectors"])

    # Same model identity checks as mergeStationInteractionMap. The extra
    # geometry captures connector shape, never operational direction or status.
    models = root/"public/models"
    raw = (models/"gangnam-isometric-catalog.json").read_bytes()
    catalog = json.loads(raw)
    digest = sha256(raw).hexdigest()
    model = catalog["source"]["sha256"]
    if model[:8] not in base["map_version"]:
        raise ValueError("Gangnam map version differs from source")
    for file in (models/"gangnam-facility-access.json", root/"src/data/stationSlopeStairs.json"):
        extra = _read(file)
        if extra["originalCatalogSha256"] != digest or extra["sourceModelSha256"] != model:
            raise ValueError("Gangnam connector geometry mismatch")
        paths.extend(p["path_xyz"] for p in extra["connectors"])
    paths.extend([p["a"], p["b"]] for p in catalog["gatePassages"])
    return layers, nodes, paths


def _interchange(root, key):
    graph = _read(root/"src/data"/(key+".json"))
    if graph["id"] != key:
        raise ValueError("Station identity mismatch")
    heights = graph["levels"]
    raw = graph["nodes"]
    nodes = [(n["id"], [n["x"], heights[n["floor"]], n["z"]], n["floor"]) for n in raw]
    by_id = {n[0]: n for n in nodes}
    paid = {n["id"]: n["paid"] for n in raw}
    paths = []
    for link in graph["edges"]:
        a, b = link["a"], link["b"]
        p, q = by_id[a][1], by_id[b][1]
        if (paid[a] != paid[b]) != (link["kind"] == "gate"):
            raise ValueError("Inconsistent gate edge")
        if (not link.get("outdoorGrade") and link["kind"] in ("gate", "walk")
                and by_id[a][2] != by_id[b][2]):
            raise ValueError("Missing vertical connector")
        # compileStation assigns via points to the FROM level. Do not join
        # unrelated endpoints, flatten levels or shortcut around a corner.
        via = [[x, p[1], z] for x,z in link.get("via", [])]
        paths.append([p, *via, q])
    return heights, nodes, paths


def _to_local(proj, origin, xyz):
    # Convert the app's X-upY-Z convention into the filter's east,north,height.
    # Reproduce tracking.train.xy exactly, including its local degree scale.
    ll = proj.wgs84(xyz[:, [0,2]])
    scale = np.array([111320*np.cos(np.deg2rad(origin[0])), 111320])
    return np.column_stack(((ll-origin)[:, ::-1]*scale, xyz[:,1]))


def _support(proj, origin, nodes, paths, spacing):
    if not np.isfinite(spacing) or not .25 <= spacing <= 2.:
        raise ValueError("Point spacing must be between 0.25 and 2 metres")
    # Work per source edge. Never interpolate between unrelated paths.
    polylines = [np.asarray(path, dtype=float) for path in paths]
    if not polylines or any(a.ndim != 2 or a.shape[1] != 3 or len(a)<2 for a in polylines):
        raise ValueError("Invalid map polyline")
    count = np.asarray([len(a) for a in polylines])
    raw = np.vstack([*polylines, nodes])
    if not np.isfinite(raw).all():
        raise ValueError("Invalid station coordinates")
    coords = _to_local(proj, origin, raw)
    start = np.ones(count.sum(), dtype=bool)
    start[count.cumsum()-1] = False
    i = np.flatnonzero(start)
    delta = coords[i+1]-coords[i]
    sizes = np.ceil(np.linalg.norm(delta, axis=1)/spacing).astype(int)
    repeat = np.maximum(0, sizes-1)
    j = np.repeat(np.arange(len(i)), repeat)
    k = np.arange(len(j))-(repeat.cumsum()-repeat)[j]+1
    mid = coords[i[j]]+delta[j]*(k/sizes[j])[:,None]
    return np.unique(np.vstack([coords, mid]), axis=0)


@dataclass(frozen=True)
class Station:
    geo: dict
    projection: Projection
    _nodes: dict
    path_count: int

    @property
    def node_names(self):
        """Stable app node IDs. Human-readable labels may repeat across floors."""
        return tuple(self._nodes)

    def reference(self, node_id, t_s=0.):
        """Known start or a separate scorer lookup: [seconds, lat, lon, level]."""
        if not np.isfinite(t_s) or t_s < 0:
            raise ValueError("Expected nonnegative seconds from recorder start")
        if node_id not in self._nodes:
            raise KeyError("Unknown local map node: "+str(node_id))
        lat, lon, level = self._nodes[node_id]
        return np.array([t_s, lat, lon, level], dtype=np.float64)

    def references(self, points, point_to_node):
        """Scorer only. Preserve visits, reject missing mappings and reversed clocks."""
        refs = [self.reference(point_to_node[point], t_s) for t_s, point in points]
        if not refs:
            raise ValueError("No measured checkpoints")
        arr = np.asarray(refs)
        if np.any(np.diff(arr[:,0]) < 0):
            raise ValueError("Nonmonotonic checkpoint times")
        return arr


def load_station(app_root, station, *, spacing_m=1.):
    """Read supported assets locally. No station coordinates or results are saved."""
    root = Path(app_root)
    proj = read_projection(root, station)
    if station == "gangnam":
        heights_by_id, nodes, paths = _gangnam(root, proj)
    else:
        heights_by_id, nodes, paths = _interchange(root, station)
    if len({row[0] for row in nodes}) != len(nodes) or not nodes:
        raise ValueError("No nodes or duplicate IDs")
    if {level for _, _, level in nodes} != set(heights_by_id):
        raise ValueError("Mismatched floor list")
    floors = sorted((_floor(k), v) for k,v in heights_by_id.items())
    levels = np.array([a for a,_ in floors], dtype=int)
    heights = np.array([b for _,b in floors], dtype=float)
    if (len(levels)<2 or np.any(np.diff(levels)<=0) or not np.isfinite(heights).all()
            or np.any(np.diff(heights)<=0)):
        raise ValueError("Invalid level heights")
    positions = np.asarray([p for _,p,_ in nodes], dtype=float)
    ll = proj.wgs84(positions[:,[0,2]])
    refs = {row[0]: (*coord, _floor(row[2])) for row,coord in zip(nodes,ll)}
    origin = proj.wgs84([0.,0.])
    xyz = _support(proj, origin, positions, paths, spacing_m)
    geo = dict(levels=levels, heights=heights, height=float(np.median(np.diff(heights))),
               xyz=xyz, origin=origin)
    return Station(geo, proj, refs, len(paths))
