"""No position is re-estimated after the scored time has passed."""
import json
from hashlib import sha256
import numpy as np
from .dev import HERE,train,add,previous
from .data import load_development
from .pace import prepare,speed,wrap
from .beam import development
from .display import Paths,display
from .match import evaluate


def extra(pred,y):
    t,p=pred
    j=previous(t,y.time)
    valid=(j>=0)&(y.time-t[j]<.25+1e-9)
    d=np.linalg.norm(p[j]-y.points,axis=1)
    d[~valid]=np.nan
    a=np.diff(y.points,axis=0)
    angle=np.arctan2(a[:,1],a[:,0])
    turns=(abs(wrap(np.diff(angle)))>=np.pi/4)
    nonzero=np.linalg.norm(a,axis=1)>.05
    turn=np.r_[False,False,turns&nonzero[:-1]&nonzero[1:]]&y.use
    b=d[y.use]
    ok=b<=5
    return {"after":int(turn.sum()),"afterHit":int(np.sum(d[turn]<=5)),
            "lostAtEnd":int(not ok[-1]),"lostWhole":int(not ok.any())}


def score(paths,values,y,model,tracker=None):
    v=speed(values,model)
    raw,out,stats=display(paths,values,v,tracker)
    scores={}
    for k,p in (("raw",raw),("display",out)):
        scores[k]=evaluate(p,y)
        scores[k].pop("jump")
        scores[k].update(extra(p,y))
    return {**scores,"motion":stats}


def report_dev():
    paths=Paths(development())
    data=[(f,prepare(obs),y) for f,obs,y in load_development()]
    report={"source":{},"folds":{},"all":{}}
    for k in ("display.py","motion.py","DISPLAY.md","match.json"):
        report["source"][k]=sha256((HERE/k).read_text(encoding="utf8").encode()).hexdigest()
    for fold in range(5):
        acc=report["folds"][str(fold)]={}
        m=train([(v,y) for f,v,y in data if f!=fold])
        for f,v,y in data:
            if f!=fold:
                continue
            for k,row in score(paths,v,y,m).items():
                add(acc.setdefault(k,{}),row)
                add(report["all"].setdefault(k,{}),row)
        print(fold,acc['display']['hit5'],acc['display']['marks'],flush=True)
    print(report["all"])
    ref=json.loads((HERE/"match.json").read_text(encoding='utf8'))["all"]["graph_fit"]
    for k,n in ref.items():
        if k!="jump":
            assert report["all"]["raw"][k]==n
    dest=HERE/"motion.json"
    if dest.exists():
        assert json.loads(dest.read_text(encoding="utf8"))==report
    else:
        with dest.open("x",encoding="utf8",newline="\n") as f:
            json.dump(report,f,indent=2);f.write("\n")


if __name__=="__main__":
    report_dev()
