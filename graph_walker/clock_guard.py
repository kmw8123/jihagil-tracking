"""Strictly isolate the single reversed label pair. No change to observations."""
from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile
import json,math,sys
import numpy as np
from . import final
from .dev import HERE
from .seal import hashes,config
from .transfer import read_walks
from .data import point,SENSORS,Inputs,Label,stream,SCALE
from .fetch import ROOT

FIRST="32f272893599734f7e6505a62e0feaecb2a3feb70d4195d064e7800d8723d471"


def invalid_indices(a):
    if not np.isfinite(a).all() or len(a)<3:
        raise ValueError("bad array")
    dt=np.diff(a[:,0])
    if np.all(dt>0):
        return []
    if len(a)!=22 or np.any(dt[:-1]<=0) or abs(dt[-1]+.174348)>1e-6:
        raise ValueError("unregistered annotation issue")
    return [20,21]


def guarded(area,rows):
    assert area==3 and len(rows)==46
    invalid=0
    with ZipFile(ROOT/"Ground Truths.zip") as gt, ZipFile(ROOT/"IMU.zip") as z:
        for r in rows:
            name=r["Trajectory Name"]
            a=np.loadtxt(BytesIO(gt.read(f"Ground Truths/{name}.csv")),delimiter=",",
                         skiprows=1,usecols=(0,1,2),ndmin=2)
            ids=invalid_indices(a)
            if not ids:
                yield from read_walks(area,[r])
                continue
            assert not invalid and r["JSON Name"]=="FF_p3.json"
            origin,anchor=(point(r[k]) for k in ("Starting Node Location","Direction Anchor"))
            assert np.linalg.norm(anchor-origin)>0
            theta=math.atan2(*(anchor-origin)[::-1])
            sensors={k:stream(z.read(f"IMU/{name}/{k}.csv"),cols) for k,cols in SENSORS.items()}
            assert a[-2,0]>max(sensors[k][-1,0] for k in ("Gyroscope","TotalAcceleration"))
            use=(np.arange(len(a))>=2)&np.any(a[:,1:]!=anchor,axis=1)
            assert use[ids].all()
            invalid+=len(ids)
            t=a[:,0].copy()
            t[ids]=np.nan
            yield Inputs(origin*SCALE[area],theta,sensors),Label(t,a[:,1:]*SCALE[area],use)
    assert invalid==2


def main():
    if not __debug__:
        raise RuntimeError("assertions needed")
    lock=hashes(["seal.json","CLOCK.md","clock_guard.py"])
    assert lock["seal.json"]==FIRST and config()==json.loads((HERE/"seal.json").read_text("utf8"))
    file=HERE/"clock.json"
    if sys.argv[1:]==["--seal"] and not file.exists():
        assert not (HERE/"region-3.json").exists()
        with file.open("x",encoding="utf8",newline="\n") as f:
            json.dump(dict(source=lock,invalidMarks=2),f,sort_keys=True,indent=2)
            f.write("\n")
        return
    assert json.loads(file.read_text("utf8"))==dict(source=lock,invalidMarks=2)
    if sys.argv[1:]==["--seal"]:
        return
    assert not sys.argv[1:] and final.read_walks is read_walks
    final.read_walks=guarded
    try:
        final.run()
    finally:
        final.read_walks=read_walks


if __name__=="__main__":
    main()
