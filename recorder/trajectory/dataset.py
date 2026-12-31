"""Build split indexes from successful conversions. Time overlap never changes the split."""
import csv
import json
from pathlib import Path
import numpy as np

def build_indexes(report):
    """Store portable, float-safe indices, no duplicated sensor traces or coordinates."""
    root = Path(report["report"]).parent
    seen = {}
    groups = {"train": [], "val": [], "test": []}
    fingerprints = set()
    for record in report["sessions"]:
        split = record["split"]
        if split not in groups or record["synthetic"]:
            continue
        station = record["station_id"].casefold()
        if station == "unknown" or seen.setdefault(station, split) != split:
            raise ValueError("역별 학습·검증·시험 분리가 필요해요.")
        if record["imu_sha256"] in fingerprints:
            raise ValueError("중복 센서 기록")
        fingerprints.add(record["imu_sha256"])
        if not record["usable"] or record["status"] != "complete":
            continue
        if split == "train" and not record["training_eligible"]:
            continue
        with np.load(record["labels"], allow_pickle=False) as y:
            for i in np.flatnonzero(y["valid"]):
                groups[split].append((record["session_id"], record["station_id"], int(i),
                                      int(y["map_valid"][i]), int(y["vertical_valid"][i])))
    # No training index for a partial batch.
    if report["errors"]:
        return {}
    counts = {}
    for split, rows in groups.items():
        if not rows:
            continue
        counts[split] = len(rows)
        with (root / (split+".csv")).open("x", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["session_id","station_id","window_index","map_available","vertical_supported"])
            w.writerows(rows)
    return counts


def iter_sessions(root, split="train"):
    """Yield one session at a time, with the sensor features separate from offline labels.

    Never mix AR, check points, quality or station identity into the input channels.
    Use the camera-relative target only where camera_valid is set.
    """
    if split not in ("train","val","test"):
        raise ValueError("split")
    root=Path(root)
    report=json.loads((root/"report.json").read_text(encoding="utf8"))
    if report["errors"]:
        raise ValueError("Partial batch")
    for rec in report["sessions"]:
        if (rec["split"]!=split or not rec["usable"] or rec["synthetic"] or
                rec["status"]!="complete" or (split=="train" and not rec["training_eligible"])):
            continue
        folder=root/("session-"+rec["session_id"])
        if folder.resolve().parent!=root.resolve():
            raise ValueError("Invalid session")
        with np.load(folder/"inputs.npz",allow_pickle=False) as x, np.load(folder/"labels.npz",allow_pickle=False) as y:
            mask=y["valid"]
            inputs={k:x[k][mask] for k in ("imu","imu_valid","baro","baro_valid","mag","mag_valid","t0_ns","t1_ns")}
            # Legacy batches lack timing channels. Do not imply zero latency for them.
            if "baro_age_s" in x and "baro_delay_s" in x:
                inputs.update({k:x[k][mask] for k in ("baro_age_s","baro_delay_s")})
            targets={k:y[k][mask] for k in ("delta_m","delta_camera_m","camera_valid","delta_map_m",
                                              "map_valid","vertical_valid","map_vertical_valid","quality","segment_id")}
            # Horizontal displacement magnitude in a two-second window, not step length or path length.
            delta=np.where(targets["map_valid"][:,None],targets["delta_map_m"],targets["delta_m"])
            targets["horizontal_m"]=np.linalg.norm(delta[:,:2],axis=1)
            yield inputs,targets
