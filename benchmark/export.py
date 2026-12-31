"""Export the fixed v1 test inputs as NumPy files for an external tracker."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .replay import check_key, packet
from .stations import ROOT, load_graph, load_map, stations, walks


def _keys(site):
    if site not in stations:
        raise ValueError("Unknown station")
    with np.load(ROOT / site / "oracle.npz", allow_pickle=False) as z:
        return z["keys"]  # Read only the reference checksums, never model predictions.


def _name(key):
    # The underlying route ID reveals the facility type. Keep it out of inputs.
    return sha256("|".join(key).encode()).hexdigest()[:24]


def _columns(xy):
    return np.column_stack((xy.real, xy.imag))


def facilities(site):
    """Only fixed facility arrays, including the three research-only Gangnam links."""
    if site not in stations:
        raise ValueError("Unknown station")
    weights = ROOT.parents[1] / "map_engine" / "weights" / (site + ".npz")
    with np.load(weights, allow_pickle=False) as data:
        return data["links"], data["nodes"], data["level"]


def _map(site, folder):
    graph = load_graph(site)
    g = dict(graph)
    g["xz"] = _columns(g.pop("xy"))
    np.savez_compressed(folder / "graph.npz", **g)
    m = load_map(site)
    links, nodes, levels = facilities(site)
    if (not np.array_equal(m["levels"], levels) or
            not np.array_equal(m["links"], links[:len(m["links"])]) or
            not np.array_equal(links[:, 6], nodes[:, 2])):
        raise ValueError("Facility or level definitions differ from the map")
    for k in (0, 1):
        n = nodes[:, k]
        if (np.any(n < 0) or np.any(n >= len(g["xz"])) or
                not np.array_equal(g["floor"][n], links[:, 2 + 3*k])):
            raise ValueError("Invalid link endpoints")
    np.savez_compressed(folder / "facilities.npz", links=links, nodes=nodes,
                        levels=levels, vertical=m["vertical"])
    return dict(vertices=len(g["xz"]), edges=len(g["edges"]), links=len(links))


def _export_site(root, site, labels):
    folder = root / "inputs" / site
    samples = folder / "walks"
    samples.mkdir(parents=True)
    answers = root / "labels" / site
    if labels:
        answers.mkdir(parents=True)
    summary = _map(site, folder)
    keys = _keys(site)
    emitted = set()
    ticks = 0
    for r in walks(site):
        for rep in range(4):
            obs = packet(r, rep)
            key = check_key(keys, len(emitted), r, rep, obs)
            filename = _name(key) + ".npz"
            if filename in emitted:
                raise ValueError("Duplicate walk")
            t, raw, fixes, pressure, start_floor, steps = obs
            np.savez_compressed(samples / filename, t=t, raw_xz=_columns(raw),
                                fix_index=fixes["index"], fix_xz=_columns(fixes["z"]),
                                fix_acc=fixes["acc"], pressure=pressure,
                                start_floor=start_floor, steps=steps)
            if labels:
                np.savez_compressed(answers / filename, t=t, xz=r["xy"], floor=r["floor"],
                                    paid=r["paid"], height=r["height"], events=r["events"],
                                    route=r["id"], repeat=rep)
            emitted.add(filename)
            ticks += len(t) - 1
    if len(emitted) != len(keys):
        raise ValueError("Incomplete station")
    return dict(**summary, walks=len(emitted), scored_ticks=ticks)


def export(out, site=None, labels=False):
    """Use a new folder. A manifest is written only after all checks pass."""
    root = Path(out)
    if site is not None and site not in stations:
        raise ValueError("Unknown station")
    root.mkdir(parents=True, exist_ok=False)
    manifest = dict(version=1, split="test", scenario="mixed", labels=bool(labels), sites={})
    for name in (stations if site is None else [site]):
        manifest["sites"][name] = _export_site(root, name, labels)
        print(name, manifest["sites"][name], flush=True)
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    return manifest


def read_input(path):
    """Restore the six arguments of Tracker.track. Only open input files here."""
    with np.load(path, allow_pickle=False) as f:
        def xy(a):
            return a[:, 0] + 1j * a[:, 1]
        fixes = dict(index=f["fix_index"], z=xy(f["fix_xz"]), acc=f["fix_acc"])
        return f["t"], xy(f["raw_xz"]), fixes, f["pressure"], float(f["start_floor"]), f["steps"]


def viewer_run(site, submitted, out):
    """Offline packaging only. submitted maps exported filename stems to vertex ID vectors."""
    keys = _keys(site)
    paths = {_name(key): j for j, key in enumerate(keys)}
    if not submitted or not set(submitted).issubset(paths):
        raise ValueError("Expected one or more exported input stems from this station")
    count = len(load_graph(site)["xy"])
    indices, outputs = [], []
    for name in sorted(submitted, key=paths.get):
        i = paths[name]
        ids = np.asarray(submitted[name])
        if (ids.dtype.kind not in "iu" or ids.shape != (int(keys[i, 3]),)
                or np.any(ids < -1) or np.any(ids >= count)):
            raise ValueError("Expected one graph vertex or -1 per tick")
        indices.append(i)
        outputs.append(ids.astype(np.int32))
    target = Path(out)
    target.mkdir(parents=True, exist_ok=True)
    with (target / (site + ".npz")).open("xb") as f:
        np.savez_compressed(f, keys=keys[indices], estimate=np.concatenate(outputs))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True, help="New output directory")
    cli.add_argument("--site", choices=stations, help="Default: all stations")
    cli.add_argument("--labels", action="store_true", help="Write separate scoring labels")
    opt = cli.parse_args()
    if opt.out.exists():
        cli.error("choose a new output path")
    export(opt.out, opt.site, opt.labels)
