"""Relay only raw motion windows, no map coordinates or labels. Run in research root."""
from pathlib import Path
from zipfile import ZipFile
import csv,subprocess,json,sys
from graph_walker.data import ROOT,verify,stream,SENSORS
from graph_walker.dev import previous
import numpy as np

HERE=Path(__file__).resolve().parent


def windows():
    for name in ("IMU.zip","batch_FF_1.csv"):
        verify(ROOT/name)
    with (ROOT/"batch_FF_1.csv").open(encoding="utf-8-sig") as f:
        rows=[r["Trajectory Name"] for r in csv.DictReader(f) if int(r["Include"])]
    assert len(set(rows))==len(rows)==42
    keys={"accel":"TotalAcceleration","gyro":"Gyroscope","gravity":"Gravity","pressure":"Barometer"}
    with ZipFile(ROOT/"IMU.zip") as z:
        times=np.arange(1,33)*.25
        for name in rows:
            frames=[dict(seconds=t) for t in times]
            for k,tag in keys.items():
                path=f"IMU/{name}/{tag}.csv"
                if k=="pressure" and path not in z.NameToInfo:
                    continue
                data=stream(z.read(path),SENSORS.get(tag,(1,3)))
                cut=previous(data[:,0],times)+1
                for frame,a,b in zip(frames,[0,*cut[:-1]],cut):
                    frame[k]=data[a:b].tolist()
            yield frames


def run(app):
    app=app.resolve()
    assert (app/"artifacts/line1/dec25/pc-gates/manifest.json").is_file()
    process=["node",str(HERE/"replay.mjs"),".",str(ROOT/"stride-ffp1-v1.bin")]
    with subprocess.Popen(process,cwd=app,stdin=subprocess.PIPE,text=True,encoding="utf8") as p:
        for frames in windows():
            p.stdin.write(json.dumps(frames,allow_nan=False,separators=(",",":"))+"\n")
        p.stdin.close()
        if p.wait():
            raise ValueError("station replay failed")


if __name__=="__main__":
    run(Path(sys.argv[1]))
