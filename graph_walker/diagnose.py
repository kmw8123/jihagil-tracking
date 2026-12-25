"""Post-evaluation descriptive comparison. No calibration and no model selection."""
from zipfile import ZipFile
import json
import numpy as np
from .clock_guard import guarded
from .dev import HERE,previous,add
from .final import distances
from .beam import Network
from .display import Paths
from .follow import variants
from .pace import prepare,speed
from .seal import load,hashes
from .data import SCALE
from .fetch import ROOT,verify
from .transfer import read_walks,batches


def quant(v):
    return [round(float(x),3) for x in np.quantile(v,[.1,.5,.9])]


def describe(area,net,obs,y,model):
    t,x,h,ok,origin=values=prepare(obs)
    ytime=y.time
    n=np.flatnonzero(np.isfinite(ytime))[-1]
    distance=np.linalg.norm(np.diff(y.points[:n+1],axis=0),axis=1).sum()
    sel=(t>=ytime[0])&(t<=ytime[n])&ok
    steps=speed(values,model)
    observed=distance/(ytime[n]-ytime[0])
    estimated=steps[sel].mean()
    def nearest(p):
        along=np.clip(((p-net.start)*net.unit).sum(axis=1),0,net.length)
        return float(np.linalg.norm(net.start+net.unit*along[:,None]-p,axis=1).min())
    gaps=np.array([nearest(p) for p in y.points[y.use]])
    target=y.points[1]-y.points[0]
    diff=abs(np.degrees(np.angle(np.exp(1j*(obs.heading-np.arctan2(*target[::-1]))))))
    vals=dict(speed=observed,modelSpeed=estimated,modelRatio=estimated/observed,
              seconds=ytime[n]-ytime[0],metres=distance,ticksPerSecond=sel.sum()/(ytime[n]-ytime[0]),
              gyroInitialDiffDeg=diff,motionFraction=(steps[sel]>0).mean(),
              dominantHz=np.median(x[sel,19]),accelAmplitude=np.median(x[sel,0]))
    return values,gaps,vals


def run():
    cfg,model=load()
    programs=["diagnose.py","region-3.json","clock.json","region-2.json","seal.json"]
    report=dict(source=hashes(programs),areas={})
    records=batches()
    for k in ("Floor Plans.zip","IMU.zip","Ground Truths.zip"):
        verify(ROOT/k)
    with ZipFile(ROOT/"Floor Plans.zip") as z:
        for area in [2,3]:
            net=Network(json.loads(z.read(f"Floor Plans/FF_p{area}.json")),SCALE[area])
            paths=Paths(net)
            allrows=[]
            gaps=[]
            num=dict(missing=0,ahead=0,behind=0,side=0,noAxis=0,hit5=0,hit3=0)
            buckets={};timeGroups={}
            report["areas"][area]=result=dict(errors=num,buckets=buckets,elapsed=timeGroups)
            for j,(obs,y) in enumerate((guarded if area==3 else read_walks)(area,records[area]),1):
                values,g,v=describe(area,net,obs,y,model)
                allrows.append(v)
                gaps.extend(g)
                pred=next(p for k,p,s in variants(paths,values,model) if k==cfg["choice"])
                d=distances(pred,y)
                ok=d<=5
                delta=pred[1][previous(pred[0],y.time[y.use])]-y.points[y.use]
                heading=np.diff(y.points,axis=0,prepend=y.points[:1])[y.use]
                length=np.linalg.norm(heading,axis=1)
                u=heading/np.maximum(length[:,None],1e-9)
                ahead=(delta*u).sum(axis=1)
                side=np.abs(delta[:,0]*u[:,1]-delta[:,1]*u[:,0])
                valid=np.isfinite(d)&~ok
                along=valid&(abs(ahead)>=side)&(length>.05)
                add(num,dict(missing=int((~np.isfinite(d)).sum()),hit3=int((d<=3).sum()),
                        hit5=int(ok.sum()),ahead=int((along&(ahead>0)).sum()),
                        behind=int((along&(ahead<0)).sum()),side=int((valid&~along&(length>.05)).sum()),
                        noAxis=int((valid&(length<=.05)).sum())))
                name="under0.8" if v["speed"]<.8 else "0.8to1" if v["speed"]<1 else "1plus"
                add(buckets.setdefault(name,{}),dict(walks=1,hit5=int(ok.sum()),n=len(d)))
                for val,hit in zip(y.time[y.use],ok):
                    group="missing" if not np.isfinite(val) else "0-30" if val<30 else "30-60" if val<60 else "60-90" if val<90 else "90+"
                    add(timeGroups.setdefault(group,{}),dict(n=1,hit5=int(hit)))
                if j%20==0:print("audit",area,j,flush=True)
            result["deciles"]={k:quant([v[k] for v in allrows]) for k in allrows[0]}
            result["graphM"]=quant(gaps)
            result["fartherThan5"]=int((np.array(gaps)>5).sum())
            prev=json.loads((HERE/("follow.json" if area==2 else "region-3.json")).read_text("utf8"))
            old=(prev["scores"]["2"] if area==2 else prev["total"])[cfg["choice"]]
            for k in ("hit3","hit5","missing"):
                assert num[k]==old[k]
            assert sum(num.values())-num["hit3"]==old["marks"]
            print(area,num,result["deciles"],buckets,flush=True)
    text=json.dumps(report,indent=2)+"\n"
    out=HERE/"diagnosis.json"
    if out.exists():
        assert out.read_text(encoding="utf8")==text
    else:
        with out.open("x",encoding="utf8",newline="\n") as f:
            f.write(text)


if __name__=="__main__":
    run()
