"""Replay only the development region FF_p2, compare actual positions."""
from graph_walker.follow import variants,fold_rows
from graph_walker.dev import HERE,add
from graph_walker.match import evaluate
from graph_walker.freeze import digest
from graph_walker.motion import extra
from graph_walker.seal import select
from graph_walker.transfer import bootstrap
import json
import numpy as np
from .check import store,manifest,HERE as folder
from .model import candidates


def run():
    models=candidates()
    follow=json.loads((HERE/"follow.json").read_text("utf8"))
    distance=json.loads((folder/"distance.json").read_text("utf8"))
    assert distance["source"]==manifest()
    assert {k:digest(v) for k,v in models.items()}==distance["weights"]
    key=select(follow)
    totals={k:{} for k in models}
    by=[]
    for i,(paths,values,y,_) in enumerate(fold_rows(2,models["original"]),1):
        marks={}
        for name,model in models.items():
            pred,stats=next((p,s) for k,p,s in variants(paths,values,model) if k==key)
            r=evaluate(pred,y)
            r.pop("jump")
            r.update(extra(pred,y))
            r.update(stats)
            add(totals[name],r)
            marks[name]=r["hit5"]
        by.append([marks['joint']-marks['original'],int(y.use.sum())])
        if i%10==0:
            print("validation walks",i,flush=True)
    assert totals["original"]==follow["scores"]["2"][key]
    def mae(name):
        return distance["scores"][name]["all"]["10"]["macroMAE"]
    ok=(mae("joint")<mae("original") and totals["joint"]["hit5"]>=totals["original"]["hit5"]
        and totals["joint"]["fast"]==0 and totals["joint"]["unlinked"]==0)
    report=dict(source=manifest(),weights=distance["weights"],scores=totals,accept=ok,
                intervalChangePp=bootstrap(by))
    store("zone.json",report)
    print("accept",ok,{k:(v["hit3"],v["hit5"],v["ends"]) for k,v in totals.items()})


if __name__=="__main__":
    run()
