"""IPIN 2017 development overlap audit. No prediction, test or GT reader."""
from collections import Counter
import json
from pathlib import Path
import zipfile

import numpy as np

from heldout_sources.ipin2017 import COUNTS, PACKAGE, ROOT, SHA256, SITE, building_of, verify


def records(part, venue):
    if part not in ("train", "validation"):
        raise ValueError("Development sets only")
    for i in range(sum(COUNTS[part].values())):
        name = f"{part}-{i:03}"
        if building_of(name) != venue:
            continue
        with np.load(SITE / part / (name + ".npz"), allow_pickle=False) as f:
            rows = f["POSI"]
        assert np.all(np.diff(rows[:, 0]) > 0)
        yield tuple(map(tuple, rows[:, 1:4].tolist()))


def edges(route):
    return zip(route, route[1:])


def classify(items, known):
    votes = Counter()
    for item in items:
        forward, reverse = item in known, item[::-1] in known
        votes["both" if forward and reverse else "forward_only" if forward
              else "reverse_only" if reverse else "unseen"] += 1
    return {k: votes[k] for k in ("forward_only", "reverse_only", "both", "unseen")}


def audit(train, validation):
    train_routes, val_routes = set(train), set(validation)
    known = {p for row in train_routes for p in row}
    marks = [p for row in validation for p in row]
    links = {ab for row in train_routes for ab in edges(row)}
    pairs = [ab for row in validation for ab in edges(row)]
    undirected = {min(ab, ab[::-1]) for ab in pairs}
    unknown = [ab for ab in pairs if ab not in links and ab[::-1] not in links]
    assert sum(classify(pairs, links).values()) == len(marks) - len(validation)
    return {
        "training_records": len(train),
        "training_distinct_sequences": len(train_routes),
        "training_distinct_without_reversals": len({min(r, r[::-1]) for r in train_routes}),
        "validation_records": len(validation),
        "validation_distinct_sequences": len(val_routes),
        "validation_distinct_without_reversals": len({min(r, r[::-1]) for r in val_routes}),
        "validation_routes": classify(validation, train_routes),
        "validation_distinct_routes": classify(val_routes, train_routes),
        "validation_marks": len(marks),
        "validation_marks_known": sum(p in known for p in marks),
        "distinct_marks": len(set(marks)),
        "distinct_marks_known": len(set(marks) & known),
        "adjacent_pairs": len(pairs),
        "adjacent": classify(pairs, links),
        "distinct_directed_adjacent": classify(set(pairs), links),
        "distinct_undirected_pairs": len(undirected),
        "distinct_undirected_pairs_known": sum(
            ab in links or ab[::-1] in links for ab in undirected),
        "unseen_pair_both_endpoints_known": sum(a in known and b in known for a, b in unknown),
        "same_xy_different_floor": sum(a[:2] == b[:2] and a[2] != b[2] for a, b in pairs),
        "floor_difference_over_one": sum(abs(a[2] - b[2]) > 1 for a, b in pairs),
    }


def car_bounds(train, validation):
    # Only the official CAR calibration file is opened. CAR.jpg is 1282 x 818 px.
    path = ROOT / (PACKAGE + ".zip")
    verify(path)
    with zipfile.ZipFile(path) as z:
        cal = z.read(PACKAGE + "/02-Supplementary_Materials/Maps/calib_mapa_CAR.cal")
    lat, lon, angle, scale = map(float, cal.decode("ascii").splitlines()[17:21])
    half = np.array([641, 409]) * scale
    result = {"image_m": np.round(2 * half, 2).tolist()}
    for key, group in (("train", train), ("validation", validation)):
        outside = []
        for row in group:
            points = np.asarray(row)
            east = (points[:, 1] - lon) * 111320 * np.cos(np.radians(lat))
            north = (points[:, 0] - lat) * 111320
            uv = (east + 1j * north) * np.exp(1j * np.radians(angle))
            outside.append((abs(uv.real) > half[0]) | (abs(uv.imag) > half[1]))
        result[key] = dict(marks=sum(map(len, group)),
                           outside=int(sum(m.sum() for m in outside)),
                           start_outside=int(sum(m[0] for m in outside)))
    return result


def main():
    report = {"archive_sha256": SHA256, "venues": {}}
    for venue in COUNTS["train"]:
        train = list(records("train", venue))
        val = list(records("validation", venue))
        item = audit(train, val)
        if venue == "CAR":
            item["bounds"] = car_bounds(train, val)
        report["venues"][venue] = item
    assert sum(item["adjacent_pairs"] for item in report["venues"].values()) == 607
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    Path(__file__).with_name("overlap.json").write_text(text, encoding="utf8", newline="\n")
    print(text)


if __name__ == "__main__":
    main()
