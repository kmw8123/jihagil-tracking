"""Local station assets only. A directed link is an observation hypothesis."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from stationmap import load_station
from stationmap.adapter import _floor, _to_local


@dataclass(frozen=True, eq=False)
class Link:
    uid: str
    physical_id: str
    kind: str
    source: int
    target: int
    xyz: np.ndarray  # east, north, model height in metres
    source_file: str
    direction_checked: bool  # map arrows only, never live service

    @property
    def rise(self):
        return float(self.xyz[-1, 2] - self.xyz[0, 2])

    @property
    def length(self):
        return float(np.linalg.norm(np.diff(self.xyz[:, :2], axis=0), axis=1).sum())


def _raw(app, station):
    def read(name):
        return json.loads((app / name).read_text(encoding="utf-8-sig"))

    if station == "gangnam":
        for name in ("public/position-lab-map.json", "public/models/gangnam-facility-access.json",
                     "src/data/stationSlopeStairs.json"):
            for c in read(name)["connectors"]:
                # The Gangnam catalogue already stores both directions if allowed.
                yield (c["id"], c["physical_connector_id"], c["movement"], c["from_floor"],
                       c["to_floor"], c["path_xyz"], name,
                       c["movement"] == "escalator" and bool(c.get("direction_evidence"))
                       and c.get("registered_bidirectional") is False)
        return

    name = "src/data/" + station + ".json"
    graph = read(name)
    nodes = {n["id"]: n for n in graph["nodes"]}
    levels = graph["levels"]
    for e in graph["edges"]:
        if e["kind"] not in ("stairs", "escalator", "elevator"):
            continue
        p, q = nodes[e["a"]], nodes[e["b"]]
        h, k = levels[p["floor"]], levels[q["floor"]]
        path = [[p["x"], h, p["z"]], *[[x, h, z] for x, z in e.get("via", [])],
                [q["x"], k, q["z"]]]
        pair = e["a"] + "/" + e["b"]
        yield pair + ":a", pair, e["kind"], p["floor"], q["floor"], path, name, False
        if not e.get("oneWay"):
            yield pair + ":b", pair, e["kind"], q["floor"], p["floor"], path[::-1], name, False


def load_links(app_root, station_id):
    """Read cross-level links in the identical ENU coordinate frame to stationmap."""
    root = Path(app_root)
    site = load_station(root, station_id)  # validate projection, identities and source hashes
    links = []
    seen = set()
    for uid, physical_id, kind, a, b, path, name, checked in _raw(root, station_id):
        if a == b or kind not in ("stairs", "escalator", "elevator"):
            continue
        source, target = _floor(a), _floor(b)
        if source not in site.geo["levels"] or target not in site.geo["levels"]:
            raise ValueError("Unregistered level")
        key = physical_id, source, target
        if key in seen:
            raise ValueError("Duplicate directed physical link")
        seen.add(key)
        xyz = _to_local(site.projection, site.geo["origin"], np.asarray(path, float))
        xyz.flags.writeable = False
        link = Link(uid, physical_id, kind, source, target, xyz, name, checked)
        if (not np.isfinite(xyz).all() or (target-source) * link.rise <= 0
                or (kind != "elevator" and link.length < 4.0)):
            raise ValueError("Inconsistent or insufficient link geometry")
        links.append(link)
    if not links or len({l.uid for l in links}) != len(links):
        raise ValueError("Missing or ambiguous link IDs")
    return tuple(links)
