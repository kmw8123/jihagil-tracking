"""Prepare Android IMU and GPS, keeping U1 pressure on a separate clock."""
from pathlib import Path
import csv
import hashlib
import json

import numpy as np

from sources import CACHE, NANTES


def imu(file):
    # Android Mimir elapsed realtime ns, uncalibrated xyz, manufacturer bias xyz
    a = np.loadtxt(file, delimiter=",", usecols=range(2, 9))
    a[:, 0] *= 1e-9
    if not np.all(np.isfinite(a)) or np.any(np.diff(a[:, 0]) <= 0):
        raise ValueError(file.name)
    return a


def gps(file):
    with file.open(newline="", encoding="utf-8") as f:
        fixes = np.asarray([[float(row[i]) for i in (11, 2, 3, 6, 5)]
                            for row in csv.reader(f) if row[1] == "GPS"])
    if not np.all(np.isfinite(fixes)) or np.any(np.diff(fixes[:, 0]) <= 0):
        raise ValueError(file.name)
    fixes[:, 0] *= 1e-9
    lat, lon = np.deg2rad(fixes[:, [1, 2]]).T
    # Tangent plane relative to the first observed GPS fix. No reference position.
    fixes[:, 1] = 6_371_000 * (lon - lon[0]) * np.cos(lat[0])
    fixes[:, 2] = 6_371_000 * (lat - lat[0])
    return fixes


def prepare():
    out = CACHE / "nantes_signals"
    out.mkdir(parents=True, exist_ok=True)
    records = {}
    for walk, modes in NANTES.items():
        path = CACHE / "nantes" / walk
        for phone, mode in zip(("A52", "GP7"), modes):
            root = path / phone
            acc, gyr = (imu(root / (sensor + "_UNCAL.csv")) for sensor in ("ACC", "GYR"))
            fixes = gps(root / "Fix.csv")
            t0 = min(arr[0, 0] for arr in (acc, gyr, fixes))
            for a in (acc, gyr, fixes):
                a[:, 0] -= t0
            key = walk + "_" + phone
            np.savez_compressed(out / (key + ".npz"), acc=acc, gyr=gyr, gps=fixes)
            dt = np.diff(fixes[:, 0])
            records[key] = {"carry": mode, "n_fixes": len(fixes),
                            "acc_Hz": round(1 / np.median(np.diff(acc[:, 0])), 2),
                            "gyro_Hz": round(1 / np.median(np.diff(gyr[:, 0])), 2),
                            "gps_span_s": round(np.ptp(fixes[:, 0]), 2),
                            "gps_max_gap_s": round(max(dt), 2),
                            "gps_reported_median_accuracy_m": round(np.median(fixes[:, 3]), 2)}
        pressure = np.loadtxt(path / "U1/pressure.csv", delimiter=",", skiprows=1)
        t = pressure[:, 0] + pressure[:, 1] * 1e-9
        if np.any(np.diff(t) <= 0):
            raise ValueError(f"U1 clock anomaly in {walk}")
        np.savez_compressed(out / (walk + "_U1.npz"), elapsed_s=t - t[0],
                            pressure_raw=pressure[:, 2])
    hashes = {p.relative_to(CACHE).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted((CACHE / "nantes").glob("*/*/*.csv"))}
    (out / "hashes.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    doc = {"purpose": "signal diagnostics only, no synchronized reference",
           "independent_walks": len(NANTES), "records": records}
    (Path(__file__).parent / "nantes_diagnostics.json").write_text(
        json.dumps(doc, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(doc, indent=2))


if __name__ == "__main__":
    prepare()
