"""Reproject source UVs and check tread geometry. No raw records are written."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
import numpy as np

ROOT = Path(__file__).resolve().parents[3] / "station-guide"
SRC = ROOT / "research/2026-12-02"
# Independently inspected images. 27 is the red no-entry sign, 29 is a blue
# arrow pointing towards the top of the image (negative glTF texture V).
TEXTURES = {27: "1ec40846cc2921d9b7863fc6887749b1b683cb9bb810136fee90898ff93a80c2",
            29: "ac381eb9610446649705479db0aee67b8ed4af4d738e0c6cd73c45fc7bc85655"}


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def array(buf, field):
    dtype = {"Float32Array": "<f4", "Uint32Array": "<u4"}[field["type"]]
    return np.frombuffer(buf, dtype, field["byteLength"] // 4,
                         field["byteOffset"]).reshape(-1, field["components"])


def signs(buf, primitives, glb):
    n, = struct.unpack_from("<I", glb, 12)
    doc = json.loads(glb[20:20 + n])
    for pid, expected in TEXTURES.items():
        row = primitives[pid]
        idx = doc["meshes"][doc["nodes"][row["nodeIndex"]]["mesh"]]["primitives"][row["primitiveIndex"]]
        tex = doc["materials"][idx["material"]]["pbrMetallicRoughness"]["baseColorTexture"]["index"]
        assert tex == row["baseColorTexture"]
        image = doc["images"][doc["textures"][tex]["source"]]
        view = doc["bufferViews"][image["bufferView"]]
        start = 28 + n + view.get("byteOffset", 0)
        assert digest(glb[start:start + view["byteLength"]]) == expected
        xyz = array(buf, row["positions"]).astype(float)
        uv = array(buf, row["uv"])
        tris = array(buf, row["indices"])
        groups = []
        for tri in tris:
            now = set(tri)
            for part in groups.copy():
                if now & part:
                    now |= part
                    groups.remove(part)
            groups.append(now)
        for group in groups:
            ids = sorted(group)
            pts = xyz[ids]
            design = np.c_[uv[ids], np.ones(len(ids))]
            fit, _, rank, _ = np.linalg.lstsq(design, pts, rcond=None)
            assert rank == 3 and np.linalg.norm(design @ fit - pts, axis=1).max() < .05
            up = -fit[1] / np.linalg.norm(fit[1])
            yield pid, (pts.min(0) + pts.max(0)) * .5, up


def check_support(row, triangles):
    assert not row["unsupportedIntervals"]
    assert any(s["primitiveId"] == 221 for s in row["segments"])
    points = []
    worst = 0
    for s in row["segments"]:
        tri = triangles[s["primitiveId"]][s["triangleId"]]
        mat = np.c_[tri[1] - tri[0], tri[2] - tri[0]]
        normal = np.cross(*mat.T)
        assert normal[1] > .98 * np.linalg.norm(normal)
        for name in ("start", "end"):
            p = np.array(s[name])
            v = np.linalg.solve(mat[[0, 2]], (p - tri[0])[[0, 2]])
            w = np.r_[1 - v.sum(), v]
            # Clamp tiny rounding at the triangle seam to the closed face.
            w = np.clip(w, 0, 1)
            assert w.sum() > 0
            worst = max(worst, np.linalg.norm(p - w @ tri / w.sum()))
            if not points or np.linalg.norm(points[-1] - p) > 1e-5:
                if name == "start" and points:
                    assert np.linalg.norm((points[-1] - p)[[0, 2]]) < 1e-5
                points.append(p)
    assert worst < .0001 and np.array_equal(points, row["path"])
    return len(row["segments"])


def match(sign, rows):
    pid, centre, up = sign
    options = []
    for row in rows:
        path = np.array(row["path"])
        ground, low = path[-1], path[0]
        heading = low - ground
        heading[1] = 0.
        heading /= np.linalg.norm(heading)
        lateral = np.array([-heading[2], 0, heading[0]])
        rel = centre - ground
        if (abs(rel[1]) < .05 and 0 <= rel @ heading <= 1.
                and abs(rel @ lateral) < .40):
            options.append((row, heading))
    assert len(options) == 1
    row, heading = options[0]
    if pid == 29:
        assert up @ heading > .99
    return row


def verify():
    if not __debug__:
        raise RuntimeError("Assertions required")
    meta = read(SRC / "integration/decoded-geometry.json")
    buf = (SRC / "integration/decoded-geometry.bin").read_bytes()
    glb = (ROOT / "public/models/gangnam-smap-original.glb").read_bytes()
    original = read(SRC / "coverage/original-surface-connectors.json")
    raw = read(ROOT / "public/position-lab-map.json")
    assert digest(buf) == meta["geometrySha256"]
    assert digest(glb) == meta["source"]["sha256"] == original["sourceSha256"]
    changed = sorted(k for k, h in raw["input_hashes"].items()
                     if digest((ROOT / k).read_bytes()) != h)
    assert changed == ["src/domain/georeference.ts", "src/services/modelNavigation.ts"]
    primitives = {v["id"]: v for v in meta["primitives"]}
    triangles = {i: array(buf, primitives[i]["positions"]).astype(float)[
        array(buf, primitives[i]["indices"])] for i in [5, 221, 294]}
    rows = [r for r in original["connectors"] if r["movement"] == "escalator"]
    active = {q["physical_connector_id"]: q for q in raw["connectors"]
              if q["movement"] == "escalator"}
    marks = list(signs(buf, primitives, glb))
    assert Counter(s[0] for s in marks) == {27: 3, 29: 3}
    used = set()
    count = down = 0
    for sign in marks:
        row = match(sign, rows)
        assert row["id"] in active and row["id"] not in used
        used.add(row["id"])
        segments = check_support(row, triangles)
        count += segments
        q = active[row["id"]]
        direct = sign[0] == 29
        assert q["travel_direction"] == ("down" if direct else "up")
        assert q["path_xyz"] == (row["path"][::-1] if direct else row["path"])
        assert not q["registered_bidirectional"] and q["operation_status"] == "unknown"
        assert q["registration"] == "model-verified" and q["evidence"] == "inferred"
        assert "smap-escalator-direction-v5" in q["source_ids"]
        if direct:
            down += segments
            assert q["from_floor"] == "G" and q["to_floor"] == "B1"
    assert len(used) == len(active) == 6
    return dict(sourceMatching=True, directSigns=3, noEntrySigns=3,
                sourceSupportedSegments=count, directSegments=down,
                changedExportInputs=len(changed), operationallyConfirmed=0)


if __name__ == "__main__":
    print(json.dumps(verify()))
