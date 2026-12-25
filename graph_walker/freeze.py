"""Freeze source and training weights before opening another map or walk."""
from hashlib import sha256
import json
import numpy as np
import sklearn
from .dev import HERE,train
from .data import load_development
from .pace import prepare

FILES=("PLAN.md","MATCH.md","DISPLAY.md","TRANSFER.md","fetch.py","data.py","dev.py",
       "pace.py","beam.py","display.py","match.py","motion.py","freeze.py","transfer.py",
       "dev.json","match.json","motion.json")


def digest(model):
    h=sha256()
    for est in model.estimators_:
        t=est.tree_
        for v in (t.children_left,t.children_right,t.feature,t.threshold,t.value):
            h.update(v.tobytes())
    return h.hexdigest()


def settings():
    return {"source":{f:sha256((HERE/f).read_text(encoding="utf8").encode()).hexdigest()
                      for f in FILES},"versions":[np.__version__,sklearn.__version__],
            "training":1,"validation":2,"test":3,"display":"graph with connected steps"}


def train_one():
    rows=[(prepare(obs),y) for i,obs,y in load_development()]
    assert len(rows)==42
    return train(rows)


def frozen():
    lock=json.loads((HERE/"freeze.json").read_text(encoding="utf8"))
    assert lock["setup"]==settings()
    model=train_one()
    assert digest(model)==lock["weights"]
    return model


if __name__=="__main__":
    lock={"setup":settings(),"weights":digest(train_one())}
    path=HERE/"freeze.json"
    if path.exists():
        assert json.loads(path.read_text(encoding="utf8"))==lock
    else:
        with path.open('x',encoding="utf8",newline="\n") as f:
            json.dump(lock,f,sort_keys=True,indent=2)
            f.write("\n")
    print("Locked training only",lock["weights"])
