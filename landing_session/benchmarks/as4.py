"""Read one NIST development walk, write only device aggregates. See PLAN.md."""
import argparse
from collections import Counter
import csv
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
from struct import Struct
import subprocess
import sys

for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

from perfloc_source import reference, sensors
from perfloc_source.height import dot_reader
from perfloc_source.inspect_development import index

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PACK = Struct("<5d")
STAIR = .35
HEADERS = ["Easting (m)", "Northing (m)", "Elevation (m)"]
INDEX = "Four_Phones/AS4/AS4_Scenario_Description_Four_Phones.csv"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def predict(raw, origin, weights):
    # Only receipt ms relative to launch and calibrated 3-component vectors.
    data = bytearray()
    counts = Counter()
    prev = -1
    for e in sensors.iter_events(raw):
        if e.sensor_type not in (1, 4, 9):
            continue
        ms = e.receipt_ms - origin
        if ms < 0:
            continue
        require(ms >= prev, "Non-monotone receipt clock")
        prev = ms
        counts[e.sensor_type] += 1
        data.extend(PACK.pack(ms, e.sensor_type, *e.values))
    require(all(counts[i] for i in (1,4,9)), "Incomplete inertial channels")
    result = subprocess.run(["node", "--single-threaded", str(HERE/"replay.mjs"), str(weights)],
                            input=data, stdout=subprocess.PIPE, check=True)
    return json.loads(result.stdout), dict(zip(("accel", "gyro", "gravity"),
                                               [counts[i] for i in (1,4,9)]))


def groups(xyz):
    dh = np.diff(xyz[:,2])
    kinds = np.where(np.abs(dh)<STAIR, 0, np.sign(dh)).astype(int)
    names = {0:"landing", 1:"up", -1:"down"}
    parts = []
    i = 0
    while i < len(kinds):
        k = kinds[i]
        j = i + 1
        while k and j < len(kinds) and kinds[j] == k:
            j += 1
        parts.append((i, j, names[k]))
        i = j
    return parts


def intervals(xyz, ms, packets, parts):
    # t=0 is a single legitimate starting state. Each query uses the
    # latest output at or before the corresponding independent mark.
    require(ms[0] == 0 and np.all(np.diff(ms)>0), "Invalid reference clock")
    n = int(ms[-1]//500)
    out = list(packets[:n])
    out.extend([(0.,0.,"missing")]*(n-len(out)))
    delta = np.array([r[:2] for r in out], float).reshape(-1,2)
    status = np.array([r[2] for r in out])
    require(set(status) <= {"moving","missing","stopped"}, "Unknown motion type")
    require(np.all(delta[status!="moving"] == 0), "Invalid nonmoving delta")
    rows = []
    for a,b,key in parts:
        start, end = int(ms[a]//500), int(ms[b]//500)
        elapsed = float(ms[b]-ms[a])/1000
        step = delta[start:end]
        motion = status[start:end]
        gt = xyz[b]-xyz[a]
        chord = np.linalg.norm(gt[:2])
        via = np.linalg.norm(np.diff(xyz[a:b+1,:2],axis=0),axis=1).sum()
        slope = np.linalg.norm(gt)
        length = np.linalg.norm(step,axis=1).sum()
        net = np.linalg.norm(step.sum(axis=0))
        require(chord > 0 and elapsed > 0 and end > start, "Empty mark interval")
        rows.append(dict(kind=key, elapsed=elapsed, horizontal=chord, rise=abs(gt[2]),
                         via=via, slope=slope, distance=length, net=net,
                         ticks=end-start, moving=int((motion=="moving").sum()),
                         missing=int((motion=="missing").sum())))
    return rows


def quant(x):
    return [round(float(v),4) for v in np.percentile(x, [25,50,75])]


def aggregate(rows):
    def field(name):
        return np.array([r[name] for r in rows],float)
    sec, ref, slope, path, net, via = [field(k) for k in
        ("elapsed","horizontal","slope","distance","net","via")]
    true_speed = ref/sec
    ticks, moving, missing = [field(k) for k in ("ticks","moving","missing")]
    err = path-ref
    return dict(count=len(rows), ticks=int(ticks.sum()), moving=int(moving.sum()),
        stopped=int((ticks-moving-missing).sum()), missing=int(missing.sum()),
        affected_by_missing=int(sum(missing>0)),
        elapsed_s=quant(sec), horizontal_m=quant(ref), rise_m=quant(field("rise")),
        max_via_minus_chord_m=round(float(max(via-ref)),5),
        inclined_m=quant(slope), horizontal_over_inclined=quant(ref/slope),
        reference_mps=quant(true_speed), reference_below_045_mps=int(sum(true_speed<.45)),
        path_m=quant(path), path_mps=quant(path/sec), path_minus_reference_mps=quant(err/sec),
        path_minus_horizontal_m=quant(err), path_minus_inclined_m=quant(path-slope),
        path_over_horizontal=quant(path/ref), path_abs_error_m=quant(abs(err)),
        over_135cm=int(sum(err>1.35)), under_120cm=int(sum(err< -1.2)),
        longer_than_inclined=int(sum(path>slope)),
        net_m=quant(net), net_minus_horizontal_m=quant(net-ref),
        net_abs_error_m=quant(abs(net-ref)), path_minus_net_m=quant(path-net))


def score(z, member, origin, packets):
    with z.open(member) as src:
        labels = np.array(list(dot_reader(src)), dtype=np.int64)
    head,*rows = list(csv.reader(StringIO(z.read(INDEX).decode("utf-8-sig"))))
    require(head[-3:] == HEADERS and len(rows)==len(labels)==183, "Unexpected development labels")
    require(np.array_equal(labels[:,0],[int(row[0]) for row in rows]), "Dot index mismatch")
    require(origin == labels[0,1], "Origin changed")
    ms = labels[:,1]-origin
    xyz = np.array([r[-3:] for r in rows],float)
    require(np.isfinite(xyz).all(), "Invalid ground truth")
    parts = groups(xyz)
    require(Counter((k,j-i) for i,j,k in parts)=={("up",3):24,("down",3):24,
            ("landing",1):38}, "Unexpected grouping")
    pieces = [(a,a+1,k) for i,j,k in parts for a in range(i,j) if k!="landing"]
    per = intervals(xyz,ms,packets,parts)
    flight = [r for r in per if r["kind"]!="landing"]
    result = {kind:aggregate([r for r in per if r["kind"]==kind])
              for kind in ("landing","up","down")}
    result["flights"] = aggregate(flight)
    result["subsegments"] = aggregate(intervals(xyz,ms,packets,pieces))
    require(result["flights"]["ticks"]+result["landing"]["ticks"]==int(ms[-1]//500),
            "Clock coverage mismatch")
    return result


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def evaluate(weights):
    pace = json.loads((ROOT/"pace_transfer/portable.json").read_text("utf8"))["digest"]
    require(hashlib.sha256(weights.read_bytes()).hexdigest()==pace, "Unexpected weights")
    report = dict(source="NIST PerfLoc Four_Phones AS4 development",
                  field_verified=False, people=1, walks=1, stationary_references=False,
                  quantiles=[.25,.50,.75], independent_test=False,
                  archive_sha256=reference.SPEC[1], weights_sha256=pace,
                  source_sha256_lf={name:digest(ROOT/name) for name in
                     ("stride_bridge/live.mjs","imu_bridge/input.mjs","imu_bridge/live.mjs",
                      "perfloc_source/sensors.py","perfloc_source/height.py",
                      "landing_session/benchmarks/as4.py","landing_session/benchmarks/replay.mjs")},
                  devices={})
    with reference.archive(offline=True) as z:
        items = index(z)
        for task,model in sorted(items):
            if task!="AS4":
                continue
            sensor = items[task,model].filename
            member = sensor.replace("_Sensors_", "_Dots_")
            with z.open(member) as src:
                origin = next(dot_reader(src))[1]
            packets, counts = predict(z.read(sensor),origin,weights)
            summary = score(z,member,origin,packets)
            report["devices"][model] = dict(samples=counts,**summary)
            x = summary["flights"]
            print(model, "48 flights | median reference vs estimated m/s",
                  x["reference_mps"][1],x["path_mps"][1],"| median excess m",
                  x["path_minus_horizontal_m"][1],"| missing",x["missing"],flush=True)
    require(len(report["devices"])==4, "Incomplete simultaneous streams")
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("pace",type=Path)
    cli.add_argument("--save",action="store_true",help="Write aggregate report in this folder")
    args = cli.parse_args()
    obj = evaluate(args.pace)
    output = HERE/"summary.json"
    if args.save:
        require(not output.is_symlink(), "Unexpected output link")
        output.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n", encoding="utf8")
    else:
        require(obj==json.loads(output.read_text("utf8")), "Aggregate changed")
        print("All device aggregates reproduced")


if __name__=="__main__":
    main()
