"""Tiny deterministic synthetic export for desktop smoke tests, never field data."""
import csv
import json
import math
from pathlib import Path


def make_fixture(path, session_id="demo-walk-v2", platform="android", seconds=16):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    if any(path.iterdir()):
        raise ValueError("Fixture requires an empty directory")
    duration = seconds * 1_000_000_000
    meta = dict(schema="jihagil.walk.v2", platform=platform, session_id=session_id,
                duration_ns=duration, status="complete", synthetic=True)
    (path / "session.json").write_text(json.dumps(meta), encoding="utf-8")
    with (path / "imu.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow("t_ns,recv_ns,kind,x,y,z".split(","))
        for i in range(seconds * 100):
            t = i * 10_000_000
            wave = math.sin(2 * math.pi * i / 50)
            recv = t + 2_000_000
            w.writerow([t, recv, "acc", 0.1, round(9.81 + 0.6 * wave, 5), 0.3])
            w.writerow([t, recv, "gyro", round(wave * 0.02, 5), 0, 0.01])
            if i % 10 == 0:
                w.writerow([t, recv, "baro", 1012.35, "", ""])
                w.writerow([t, recv, "mag", 11, 17, 25])
    with (path / "location.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow("t_ns,recv_ns,provider,lat,lon,accuracy_m".split(","))
    with (path / "pose.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow("t_ns,recv_ns,state,x,y,z,qx,qy,qz,qw,reason".split(","))
        for i in range(seconds * 25):
            t = i * 40_000_000
            w.writerow([t, t+3_000_000, "tracking", 0, 0, -i/25, 0, 0, 0, 1, ""])
    return path


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    make_fixture(parser.parse_args().path)
