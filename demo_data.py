"""Generate three synthetic walk.v2 archives locally, without reading any field data."""
import argparse
import csv
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from recorder.trajectory.io import HEADERS, S

HZ = 100
SECONDS = 60
# Each walk has its own speed, turning direction and altitude profile.
WALKS = (
    ("train", "demo-a", "android", 1.25, +1, +3.0),
    ("val",   "demo-b", "ios",     1.10, -1, -2.8),
    ("test",  "demo-c", "android", 1.38, -1, +3.2),
)


def _csv(header, rows):
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(header.split(","))
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def _walk(alias, platform, speed, turn, rise):
    # A toy corridor, pause, 90° turn and grade change. This describes a
    # pipeline exercise only, not a calibrated model of phone or human motion.
    t = np.arange(SECONDS * HZ) / HZ

    def ramp(start, end):
        f = np.clip((t - start) / (end - start), 0., 1.)
        return f*f*(3.-2.*f)

    pace = ramp(1, 3) - ramp(17, 19) + ramp(22, 24) - ramp(56, 58)
    v = speed * pace * (1. + .12*np.sin(.35*t) - .23*(ramp(34, 36)-ramp(47, 49)))
    heading = turn * (np.pi / 2) * ramp(27, 30)
    hx, hy = np.sin(heading), np.cos(heading)
    x, y = np.cumsum(v*hx)/HZ, np.cumsum(v*hy)/HZ
    height = rise * ramp(35, 48)
    phase = 2*np.pi*np.cumsum(v/.69)/HZ
    # Phone upright, camera towards the direction of motion. The pose
    # convention is +X right, +Y up and -Z forward at the start.
    yaw_rate = np.gradient(heading)*HZ
    acc = np.column_stack((v*yaw_rate + .3*pace*np.cos(phase/2),
                           9.81 + 1.25*pace*np.sin(phase),
                           -np.gradient(v)*HZ - .4*pace*np.cos(phase)))
    gyro = np.column_stack((.065*pace*np.sin(phase), -yaw_rate, .08*pace*np.cos(phase/2)))
    mag = np.column_stack((-22*hx, np.full(len(t), -39.), -22*hy))
    baro = 1013.25*np.exp(-height/8434.)
    duration = SECONDS*S
    imu, poses, clocks, locations = [], [], [], []
    ios = platform == "ios"
    for i in range(len(t)):
        at = i*(S//HZ)
        for kind, value in (("acc", acc[i]), ("gyro", gyro[i])):
            imu.append((at, at+2_000_000, kind, *np.round(value, 6)))
        if i % 10 == 0:
            imu.append((at, at+2_000_000, "mag", *np.round(mag[i], 6)))
        if i % (HZ if ios else 10) == 0:
            recv = at + (2_700_000_000 if ios else 10_000_000)
            if recv <= duration:
                imu.append((at, recv, "baro", round(baro[i], 6), "", ""))
        if i % 4 == 0:
            a = -heading[i]/2
            poses.append((at, at+4_000_000, "tracking", x[i], height[i], -y[i],
                          0, np.sin(a), 0, np.cos(a), ""))
            clocks.append((at, at+4_000_000, "realtime"))
        if i % (HZ*5) == 0:
            # Arbitrary synthetic coordinates near (0°, 0°), plus a bias.
            locations.append((at, at+300_000_000, "corelocation" if ios else "fused",
                              (y[i]+2)/111320, (x[i]-4)/111320, 8))
    meta = dict(schema="jihagil.walk.v2", session_id=alias, platform=platform,
                duration_ns=duration, status="complete", synthetic=True)
    files = {
        "session.json": json.dumps(meta, sort_keys=True).encode("utf-8"),
        "imu.csv": _csv(HEADERS["imu.csv"], sorted(imu, key=lambda row: row[1])),
        "pose.csv": _csv(HEADERS["pose.csv"], poses),
        "location.csv": _csv(HEADERS["location.csv"], locations),
    }
    if not ios:
        files["pose_clock.csv"] = _csv("t_ns,recv_ns,source", clocks)
    return files


def generate(output):
    output = Path(output)
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("데모에는 새 폴더 또는 빈 폴더를 지정하세요.")
    (output/"raw").mkdir(parents=True)
    manifest = []
    for split, site, platform, speed, turn, rise in WALKS:
        alias = f"demo-{split}"
        filename = f"raw/{alias}.zip"
        files = _walk(alias, platform, speed, turn, rise)
        with zipfile.ZipFile(output/filename, "x") as archive:
            for name, data in files.items():
                archive.writestr(zipfile.ZipInfo(name), data, compress_type=zipfile.ZIP_DEFLATED)
        manifest.append((filename, alias, site, split))
    path = output/"manifest.csv"
    path.write_bytes(_csv("file,alias,site,split", manifest))
    # recorder.trajectory uses session IDs. The training entry point instead
    # accepts explicit archive paths and aliases in manifest.csv.
    (output/"sessions.csv").write_bytes(_csv("session_id,station_id,split", [r[1:] for r in manifest]))
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", nargs="?", default="demo_data", help="New or empty demo folder")
    args = p.parse_args()
    try:
        print(generate(args.out))
    except (OSError, ValueError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
