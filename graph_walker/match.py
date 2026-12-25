"""Replay only FF_p1 by split and retain aggregate errors, never traces."""
import json
from hashlib import sha256
import numpy as np
from .dev import HERE,train,assess,add,previous
from .data import load_development
from .pace import prepare,speed,cardinal
from .beam import follow,development


def evaluate(pred,y,jumps=0):
    t,p=pred
    row=assess(pred,y)
    j=previous(t,y.time)
    visible=(j>=0)&(y.time-t[j]<.25+1e-9)
    d=np.linalg.norm(p[j]-y.points,axis=1)
    d[~visible]=np.nan
    d=d[y.use]
    assert int(np.sum(d<=5))==row["hit5"]
    row["endErrorCm"]=round(d[-1]*100) if np.isfinite(d[-1]) else 0
    row["endMissing"]=int(not np.isfinite(d[-1]))
    row["jump"]=jumps
    row["frames"]=len(t)
    row["reached95"]=int(row["hit5"]>=.95*len(d))
    return row


def candidates(net,v,model):
    u=speed(v,model)
    yield "axis_fixed",cardinal(v,np.full(len(u),1.1)),0
    yield "axis_fit",cardinal(v,u),0
    yield "graph_fit",*follow(net,v,u)
    yield "graph_fixed",*follow(net,v,np.where(u>0,1.1,0.))


def report_dev():
    net=development()
    rows=[(i,prepare(obs),truth) for i,obs,truth in load_development()]
    report={"source":{},"folds":{},"all":{}}
    for k in ("dev.py","data.py","pace.py","beam.py","match.py","MATCH.md","dev.json"):
        report["source"][k]=sha256((HERE/k).read_text(encoding="utf8").encode()).hexdigest()
    for fold in range(5):
        acc=report["folds"][str(fold)]={}
        model=train([(v,y) for f,v,y in rows if f!=fold])
        for f,v,y in rows:
            if f!=fold:
                continue
            for k,pred,jumps in candidates(net,v,model):
                row=evaluate(pred,y,jumps)
                add(acc.setdefault(k,{}),row)
                add(report["all"].setdefault(k,{}),row)
        print(fold,[(k,q["hit5"],q["marks"]) for k,q in acc.items()],flush=True)
    print(report["all"])
    out=HERE/"match.json"
    if out.exists():
        assert json.loads(out.read_text(encoding="utf8"))==report
    else:
        with out.open("x",encoding="utf8",newline="\n") as fp:
            json.dump(report,fp,indent=2);fp.write("\n")


if __name__=="__main__":
    report_dev()
