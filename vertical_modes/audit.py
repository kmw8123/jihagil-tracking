"""Export aggregate reports only. Never open any sensor trial or refit a model."""
from pathlib import Path
import argparse
import json
import hashlib

DEST = Path(__file__).parent / "metrics.json"


def check(r):
    """Reconcile all metrics using only the integer confusion table."""
    c = r["confusion"]
    assert len(c) == 7 and all(len(row) == 8 for row in c)
    assert all(isinstance(n, int) and n >= 0 for row in c for n in row)
    assert r["n"] == sum(map(sum, c))
    pos = sum(map(sum, c[1:]))
    hit = sum(sum(row[1:7]) for row in c[1:])
    unavailable = sum(row[7] for row in c)
    facility = sum(c[i][j] for i in range(1, 7) for j in range(1, 7)
                   if (i + 1) // 2 == (j + 1) // 2)
    direction = sum(c[i][j] for i in range(1, 7) for j in range(1, 7)
                    if i % 2 == j % 2)
    joint = sum(c[i][i] for i in range(1, 7))
    def rate(k, n):
        return [k, n, round(100 * k / n, 2) if n else None]
    assert r["detection"] == rate(hit, pos)
    assert r["false_alarm"] == rate(sum(c[0][1:7]), sum(c[0]))
    assert r["unknown"] == unavailable
    assert r["facility_if_detected"] == rate(facility, hit)
    assert r["facility_with_misses"] == rate(facility, pos)
    assert r["direction_with_misses"] == rate(direction, pos)
    assert r["facility_and_direction"] == rate(joint, pos)
    assert r["all_labels"] == rate(joint + c[0][0], r["n"])


def validate(bundle):
    a = bundle["experiment"]
    b = bundle["extra_stairs"]
    assert a["labels"] == ["other", "stairs_up", "stairs_down", "elevator_up",
                            "elevator_down", "escalator_up", "escalator_down"]
    for r in [*a["validation"].values(), *a["test"].values(), b["results"]]:
        check(r)
    replay = a["advio_route_replay"]
    assert (replay["pressure_candidates"] - replay["unmatched_candidates"]
            == replay["all"]["pressure_candidates_matched"])
    for k in ("all", "escalator"):
        r = replay[k]
        for key in ("known_bounds", "automatic"):
            check(r[key])
            assert r[key]["n"] == r["total"]
    for g in a["groups"].values():
        assert g["events"] == sum(g["class_counts"])
    for i, label in enumerate(a["labels"][:5]):
        assert a["inventory"][label]["smartphone_trials"] == sum(
            g["class_counts"][i] for g in a["groups"].values())
    c = a["test"]["all"]["confusion"]
    assert [sum(row) for row in c] == a["groups"]["final"]["class_counts"]
    for i in range(7):
        for j in range(8):
            assert c[i][j] == sum(a["test"][k]["confusion"][i][j]
                                  for k in ("pressure", "no_pressure"))
    assert b["kept_up"] + b["kept_down"] == b["results"]["n"]
    assert sum(v["smartphone_trials"] for k, v in a["inventory"].items()
               if k != "other") + b["results"]["n"] == 2057


def export():
    from .prepare import CACHE, sha
    def read(key):
        return json.loads((CACHE / (key + ".json")).read_text(encoding="utf-8"))
    a = read("facility_results")
    assert read("facility_freeze") == {k: v for k, v in a.items() if k not in ("test", "groups")}
    assert read("facility_opened") == a["hashes"]
    assert sha(CACHE / "facility.joblib") == a["hashes"]["model"]
    for name in ("prepare", "experiment"):
        assert sha(DEST.with_name(name + ".py")) == a["hashes"][name]
    b = read("supplemental")
    assert set(a) == {"dataset", "sklearn", "labels", "inventory", "validation",
                       "selected", "advio_route_replay", "hashes", "test", "groups"}
    assert set(b) == {"people", "raw_files", "kept_up", "kept_down", "results"}
    bundle = dict(experiment=a, extra_stairs=b)
    validate(bundle)
    DEST.write_text(json.dumps(bundle, ensure_ascii=False, indent=2, allow_nan=False)
                    + "\n", encoding="utf-8", newline="\n")


def check_external(bundle):
    data = json.loads(DEST.with_name("hapt_metrics.json").read_text(encoding="utf-8"))
    assert data["model"] == bundle["experiment"]["hashes"]["model"]
    assert data["script"] == hashlib.sha256(DEST.with_name("hapt.py").read_bytes()).hexdigest()
    check(data["results"])
    assert data["upstairs"] + data["downstairs"] == data["results"]["detection"][1]
    assert data["other"] == data["results"]["false_alarm"][1]
    assert data["raw_up"] >= data["upstairs"] and data["raw_down"] >= data["downstairs"]
    assert data["labels"] >= data["results"]["n"]
    total = (sum(v["smartphone_trials"] for k, v in bundle["experiment"]["inventory"].items()
                 if k != "other") + bundle["extra_stairs"]["results"]["n"]
             + data["results"]["detection"][1])
    assert total == 2418
    print("Phone trials with facility and direction labels", total)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--export", action="store_true")
    if p.parse_args().export:
        export()
    bundle = json.loads(DEST.read_text(encoding="utf-8"))
    validate(bundle)
    check_external(bundle)
    print("Frozen aggregate checks passed", hashlib.sha256(DEST.read_bytes()).hexdigest())
