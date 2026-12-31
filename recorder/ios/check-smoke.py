"""Simulator-only fixture. Never reads a physical phone or writes to a repository."""

import csv
import json
import os
import sys
import time
import zipfile
from pathlib import Path


def check(directory, marker=None):
    stamp = Path(marker).stat().st_mtime_ns if marker else -1
    for _ in range(90):
        for file in Path(directory).glob("*/session.json"):
            if file.stat().st_mtime_ns < stamp:
                continue
            meta = json.loads(file.read_text())
            if meta.get("status") == "complete":
                return verify(file.parent, meta)
        time.sleep(1)
    raise RuntimeError("No complete simulator fixture found")


def verify(folder, meta):
    assert meta["schema"] == "jihagil.walk.v2" and meta["platform"] == "ios"
    assert meta["synthetic"] is True
    assert meta["session_id"] == folder.name and meta["duration_ns"] > 0
    expected = {
        "imu": "t_ns,recv_ns,kind,x,y,z",
        "location": "t_ns,recv_ns,provider,lat,lon,accuracy_m",
        "pose": "t_ns,recv_ns,state,x,y,z,qx,qy,qz,qw,reason",
    }
    for name, header in expected.items():
        with (folder / (name + ".csv")).open(encoding="utf8") as stream:
            head, *rows = csv.reader(stream)
        assert head == header.split(",") and rows
        for row in rows:
            assert len(row) == len(head)
            assert 0 <= int(row[0]) <= int(row[1]) <= meta["duration_ns"]
        if name == "imu":
            assert {r[2] for r in rows} == {"acc", "gyro", "baro", "mag"}
            assert len(rows) > 1200
            assert all(r[4:] == ["", ""] and float(r[3]) == 1013 for r in rows if r[2] == "baro")
        elif name == "location":
            assert rows[0][2] == "corelocation"
        else:
            assert rows[0][2] == "paused" and rows[-1][2] == "stopped"
            assert sum(r[2] == "tracking" for r in rows) > 100
            assert all(not any(row[3:10]) for row in rows if row[2] != "tracking")
            pose = next(r for r in rows if r[2] == "tracking")
            assert list(map(float, pose[3:5] + pose[6:10])) == [1, 2, 0, 0, 0, 1]
    if "RUNNER_TEMP" in os.environ and meta.get("synthetic") is True:
        with zipfile.ZipFile(
            Path(os.environ["RUNNER_TEMP"]) / "ios-synthetic.zip", "w", zipfile.ZIP_DEFLATED
        ) as z:
            for name in ("session.json", "imu.csv", "location.csv", "pose.csv"):
                z.write(folder / name, name)
    print("Simulator launch, automatic save, three CSV headers, timestamps and pose states OK")


if __name__ == "__main__":
    check(*sys.argv[1:])
