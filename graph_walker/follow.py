"""Compare connected output policies without changing the posterior."""
import json
from hashlib import sha256
from zipfile import ZipFile
import numpy as np
from .data import load_development,SCALE
from .dev import HERE,train,add
from .fetch import ROOT
from .pace import DT,prepare,speed
from .transfer import batches,read_walks
from .motion import extra
from .match import evaluate
from .display import Paths
from .beam import Beam,Network,development
from .freeze import frozen

NAMES=("original","budget","cluster","agree")


def alternative(paths,start,goal,edges,steps,cost,mode):
    # A bounded set of well-supported competitors. Always include the
    # hypothesis selected by the raw estimator.
    q=np.arange(min(8,len(edges)))
    if goal not in q:
        q=np.append(q,goal)
    v=np.exp(-cost[q]/1.25)
    v/=v.sum()
    p=paths.net.start[edges[q]]+paths.net.unit[edges[q]]*steps[q,None]
    mean=np.average(p,axis=0,weights=v)
    spread=np.linalg.norm(p-mean,axis=1)
    if np.dot(v,spread)<.38:
        return goal
    options=[paths.move(start,(edges[i],steps[i]),.4) for i in q]
    distance=np.array([g for pose,g in options])
    if mode=="cluster":
        rank=np.minimum(4.,spread)+.32*cost[q]+.36*np.minimum(5.,distance)
    else:
        xy=np.array([paths.position(*pose) for pose,g in options])
        delta=np.linalg.norm(xy[:,None]-xy[None,:],axis=2)
        support=(np.exp(-delta**2/.08)@v)
        rank=np.minimum(4.,spread)+.32*cost[q]-1.2*support
    rank[~np.isfinite(distance)]=np.inf
    return q[rank.argmin()]


def variants(paths,values,model):
    t,x,h,ok,origin=values
    net=paths.net
    tracker=Beam(net,origin)
    v=speed(values,model)
    poses={key:paths.nearest(origin) for key in NAMES}
    out={key:np.full((len(t),2),np.nan) for key in poses}
    count={k:dict(changes=0,unlinked=0,lagOver5=0,fast=0) for k in poses}
    linked={k:True for k in poses}
    for i in range(len(t)):
        if not ok[i]:
            continue
        if v[i]>0:
            raw=tracker.take(h[i],v[i]*DT)
            e,u,_,_,cost=tracker.hyp
            xy=net.start[e]+net.unit[e]*u[:,None]
            goal=np.linalg.norm(xy-raw,axis=1).argmin()
        for key,start in poses.items():
            p0=paths.position(*start)
            if not v[i]>0:
                if linked[key]:
                    out[key][i]=p0
                continue
            idx=goal
            pace=DT*v[i]
            if key in ("cluster","agree") and np.linalg.norm(p0-raw)>1.:
                idx=alternative(paths,start,goal,e,u,cost,key)
            limit=min(.75,1.7*pace+.06) if key=="original" else .75
            poses[key],gap=paths.move(start,(e[idx],u[idx]),limit)
            linked[key]=bool(np.isfinite(gap))
            if not linked[key]:
                count[key]["unlinked"]+=1
                continue
            count[key]["changes"]+=int(idx!=goal)
            count[key]["lagOver5"]+=int(gap>5.)
            out[key][i]=paths.position(*poses[key])
            length=np.linalg.norm(out[key][i]-p0)
            count[key]["fast"]+=int(length>.750001)
            assert length<=limit+1.e-5
    for k,p in out.items():
        yield k,(t,p),count[k]


def fold_rows(area,model):
    if area==1:
        paths=Paths(development())
        data=[(f,prepare(obs),y) for f,obs,y in load_development()]
        for fold in range(5):
            m=train([(v,y) for f,v,y in data if f!=fold])
            for f,v,y in data:
                if f==fold:
                    yield paths,v,y,m
    elif area==2:
        with ZipFile(ROOT/"Floor Plans.zip") as z:
            paths=Paths(Network(json.loads(z.read("Floor Plans/FF_p2.json")),SCALE[2]))
        for obs,y in read_walks(2,batches()[2]):
            yield paths,prepare(obs),y,model
    else:
        raise ValueError("development areas only")


def evaluate_policies():
    model=frozen()
    report={"source":{},"scores":{}}
    for f in ("freeze.json","motion.json","region-2.json","follow.py","FOLLOW.md"):
        report["source"][f]=sha256((HERE/f).read_text(encoding='utf8').encode()).hexdigest()
    for area in [1,2]:
        totals=report["scores"][str(area)]={}
        for i,(paths,v,y,m) in enumerate(fold_rows(area,model)):
            for k,pred,stats in variants(paths,v,m):
                v1=evaluate(pred,y)
                v1.pop("jump")
                v1.update(extra(pred,y))
                add(totals.setdefault(k,{}),dict(**stats,**v1))
            if (i+1)%20==0:
                print("Area",area,"replayed",i+1,flush=True)
        f,block=("motion.json","all") if area==1 else ("region-2.json","total")
        prev=json.loads((HERE/f).read_text(encoding="utf8"))[block]["display"]
        for k,n in prev.items():
            assert totals["original"][k]==n,(k,n)
        print(area,{k:[s["hit3"],s["hit5"],s["ends"],s["marks"],s["fast"]] for k,s in totals.items()},flush=True)
    def criteria(k):
        a,b=[v[k] for v in report["scores"].values()]
        return (-a["fast"]-b["fast"], min(a["hit5"]/a["marks"],b["hit5"]/b["marks"]),
                a["ends"]+b["ends"],a["hit3"]+b["hit3"])
    report["choice"]=max(NAMES,key=criteria)
    print("Choice",report["choice"])
    dest=HERE/"follow.json"
    if dest.exists():
        assert json.loads(dest.read_text(encoding="utf8"))==report
    else:
        with dest.open('x',encoding='utf8',newline='\n') as f:
            json.dump(report,f,indent=2);f.write("\n")


if __name__=="__main__":
    evaluate_policies()
