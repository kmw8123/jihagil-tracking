"""Build Android-format messages from development inertial data without position metadata."""
import subprocess,sys,json,csv
from zipfile import ZipFile
from pathlib import Path
import numpy as np
from graph_walker.data import ROOT,verify,stream
from pace_transfer.export import NAME

HERE=Path(__file__).resolve().parent


def inputs():
    for k in ("IMU.zip","batch_FF_1.csv"):
        verify(ROOT/k)
    with (ROOT/"batch_FF_1.csv").open(encoding="utf-8-sig") as f:
        rows=[r["Trajectory Name"] for r in csv.DictReader(f) if int(r["Include"])]
    assert len(set(rows))==len(rows)==42
    names=dict(acc="TotalAcceleration",gyro="Gyroscope",rotation="Orientation",baro="Barometer")
    with ZipFile(ROOT/"IMU.zip") as z:
        for name in rows:
            messages=[]
            for k,v in names.items():
                cols={"rotation":(1,4,3,2,5),"baro":(1,3)}.get(k,(1,4,3,2))
                data=stream(z.read(f"IMU/{name}/{v}.csv"),cols)
                tail=-1
                for values in data[data[:,0]<=8]:
                    ns=round(float(values[0])*1.e9)
                    assert ns>tail
                    tail=ns
                    event=values[1:]
                    if k=="rotation":
                        assert .999<np.linalg.norm(event)<1.001
                        event=(event[:3] if event[3]>=0 else -event[:3])
                    elif k=="baro":
                        event=event*100.
                    messages.append([ns,k,event.tolist()])
            yield sorted(messages,key=lambda m:m[0])


def run(path):
    app=path.resolve()
    assert (app/"artifacts/line1/dec26/pc-gates/manifest.json").exists()
    cmd=["node",str(HERE/"replay.mjs"),".",str(ROOT/NAME)]
    with subprocess.Popen(cmd,cwd=app,text=True,encoding="utf8",stdin=subprocess.PIPE) as p:
        for block in inputs():
            p.stdin.write(json.dumps(block,allow_nan=False,separators=(",",":"))+"\n")
        p.stdin.close()
        if p.wait():
            raise RuntimeError("packet replay failed")


if __name__=="__main__":
    run(Path(sys.argv[1]))
