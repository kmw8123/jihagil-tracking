"""Repeatable validation on a new physical zone, sealed until code freeze."""
from zipfile import ZipFile
import csv
import json
import math
import numpy as np
from .fetch import ROOT,verify
from .data import Inputs,Label,SENSORS,SCALE,point,stream
from .dev import HERE,features,add
from .pace import prepare,speed,cardinal
from .beam import Network
from .display import Paths
from .motion import score,extra
from .match import evaluate
from .freeze import frozen,digest


def batches():
    lists={}
    names=set()
    for area,count in [(1,42),(2,64),(3,46)]:
        path=ROOT/f"batch_FF_{area}.csv"
        verify(path)
        with path.open(encoding="utf-8-sig") as f:
            records=[r for r in csv.DictReader(f) if int(r["Include"])]
        ids={r["Trajectory Name"] for r in records}
        if len(records)!=count or len(ids)!=count or names.intersection(ids):
            raise ValueError("unexpected count or repeated recording")
        lists[area]=records
        names.update(ids)
    return lists


def read_walks(area,rows):
    assert area in (2,3)
    with ZipFile(ROOT/"IMU.zip") as z,ZipFile(ROOT/"Ground Truths.zip") as gt:
        for r in rows:
            name=r["Trajectory Name"]
            assert r["JSON Name"]==f"FF_p{area}.json"
            start,anchor=[point(r[k]) for k in ("Starting Node Location","Direction Anchor")]
            if not np.linalg.norm(anchor-start)>0:
                raise ValueError("missing start heading")
            theta=math.atan2(*(anchor-start)[::-1])
            sensors={k:stream(z.read(f"IMU/{name}/{k}.csv"),cols) for k,cols in SENSORS.items()}
            obs=Inputs(start*SCALE[area],theta,sensors)
            a=stream(gt.read(f"Ground Truths/{name}.csv"),(0,1,2))
            assert np.all(np.diff(a[:,0])>0)
            use=(np.arange(len(a))>=2)&np.any(a[:,1:]!=anchor,axis=1)
            assert use.any()
            yield obs,Label(a[:,0],a[:,1:]*SCALE[area],use)


def bootstrap(rows):
    b=np.array(rows)
    pick=np.random.default_rng(20261226).integers(0,len(b),size=(4000,len(b)))
    nums=b[pick].sum(axis=1)
    return [round(v,3) for v in np.quantile(100*nums[:,0]/nums[:,1],[.025,.975])]


def run(area):
    if area!=2:
        raise ValueError("final region is sealed")
    model=frozen()
    rows=batches()[area]
    for name in ["Floor Plans.zip","IMU.zip","Ground Truths.zip"]:
        verify(ROOT/name)
    with ZipFile(ROOT/"Floor Plans.zip") as z:
        net=Network(json.loads(z.read(f"Floor Plans/FF_p{area}.json")),SCALE[area])
    paths=Paths(net)
    report={"area":area,"training":1,"weights":digest(model),"data":{},"total":{}}
    by={}
    for obs,y in read_walks(area,rows):
        v=prepare(obs)
        result=score(paths,v,y,model)
        # Fixed prior replicates the original gyro-only baseline. Do not fit
        # any model on the validation records.
        first=features(obs)
        avail=first[3]
        theta=first[2]['gyro']
        u=np.column_stack([np.cos(theta),np.sin(theta)])
        p=obs.origin+(.25*1.1*np.where(avail[:,None],u,0)).cumsum(axis=0)
        p[~avail]=np.nan
        for k,pred in (("gyro_fixed",(first[0],p)),("axis_fit",cardinal(v,speed(v,model)))):
            result[k]=evaluate(pred,y)
            result[k].pop("jump")
            result[k].update(extra(pred,y))
        add(report["data"],dict(trips=1,all=len(y.use),used=int(y.use.sum()),anchorExtra=int((~y.use[2:]).sum())))
        for key,stats in result.items():
            add(report["total"].setdefault(key,{}),stats)
            if key!="motion":
                by.setdefault(key,[]).append([stats["hit5"],stats["marks"]])
        if report["data"]["trips"]%16==0:
            print("replayed",report["data"]["trips"],flush=True)
    report["interval"]={key:bootstrap(r) for key,r in by.items()}
    assert report["total"]["motion"]["shownFast"]==0
    for key in by:
        assert report["total"][key]["marks"]==report["data"]["used"]
    print(report,flush=True)
    output=HERE/f"region-{area}.json"
    if output.is_file():
        assert json.loads(output.read_text(encoding="utf8"))==report
    else:
        with output.open("x",encoding="utf8",newline="\n") as f:
            json.dump(report,f,indent=2)
            f.write("\n")


if __name__=="__main__":
    run(2)
