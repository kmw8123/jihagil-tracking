"""Read selected sensors in memory. Never extract archive paths or store record IDs."""
from dataclasses import dataclass
from hashlib import sha256
from zipfile import ZipFile
from io import BytesIO
import csv, math
import numpy as np
from .fetch import verify, ROOT

SCALE={1:.03155116388, 2:.04490127515, 3:.04490127515}
SENSORS={"TotalAcceleration":(1,4,3,2),"Gravity":(1,4,3,2),
         "Gyroscope":(1,4,3,2),"Orientation":(1,8)}

@dataclass(frozen=True)
class Inputs:
    origin: np.ndarray
    heading: float
    sensors: dict

@dataclass(frozen=True)
class Label:
    time: np.ndarray
    points: np.ndarray
    use: np.ndarray


def point(s):
    a,b=map(float,s.strip("()").split(","))
    return np.array([a,b])


def stream(data, cols):
    v=np.loadtxt(BytesIO(data),delimiter=",",skiprows=1,usecols=cols,ndmin=2)
    if not np.isfinite(v).all() or len(v)<1 or np.any(np.diff(v[:,0])<0):
        raise ValueError("invalid stream")
    return v


def load_development():
    yield from _read(1)


def _read(area):
    if area!=1:
        raise ValueError("non-development split locked")
    for key in ("IMU.zip","Ground Truths.zip",f"batch_FF_{area}.csv"):
        verify(ROOT/key)
    with (ROOT/f"batch_FF_{area}.csv").open(encoding="utf-8-sig") as fp:
        rows=[r for r in csv.DictReader(fp) if int(r["Include"])]
    assert len(rows)==42
    assert len({r["Trajectory Name"] for r in rows})==len(rows)
    ordered=sorted(rows,key=lambda r:sha256(r["Trajectory Name"].encode()).digest())
    with ZipFile(ROOT/"IMU.zip") as z,ZipFile(ROOT/"Ground Truths.zip") as gt:
        for i,r in enumerate(ordered):
            assert r["JSON Name"]==f"FF_p{area}.json"
            name=r["Trajectory Name"]
            start=point(r["Starting Node Location"])
            anchor=point(r["Direction Anchor"])
            assert np.linalg.norm(anchor-start)>0
            heading=math.atan2(*(anchor-start)[::-1])
            streams={k:stream(z.read(f"IMU/{name}/{k}.csv"),cols) for k,cols in SENSORS.items()}
            obs=Inputs(start*SCALE[area],heading,streams)
            a=stream(gt.read(f"Ground Truths/{name}.csv"),(0,1,2))
            assert np.all(np.diff(a[:,0])>0)
            use=np.arange(len(a))>=2
            use&=np.any(a[:,1:]!=anchor,axis=1)
            yield i%5,obs,Label(a[:,0],a[:,1:]*SCALE[area],use)
