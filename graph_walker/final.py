"""Preselected, connected display against controls in a reserved physical region."""
from zipfile import ZipFile
import json
import numpy as np
from .fetch import ROOT,verify
from .data import SCALE
from .dev import HERE,features,previous,add
from .pace import prepare,speed,cardinal
from .beam import Network
from .display import Paths,display
from .motion import extra
from .match import evaluate
from .transfer import batches,read_walks,bootstrap
from .follow import variants
from .seal import load,hashes


def distances(pred,truth):
    t,p=pred
    i=previous(t,truth.time)
    seen=(i>=0)&(truth.time-t[i]<.25+1.e-9)
    return np.where(seen,np.linalg.norm(p[i]-truth.points,axis=1),np.nan)[truth.use]


def predict(obs,paths,model,choice):
    v=prepare(obs)
    pace=speed(v,model)
    raw,original,stats=display(paths,v,pace)
    t,_,heads,ok,_=features(obs)
    theta=heads["gyro"]
    u=np.column_stack([np.cos(theta),np.sin(theta)])
    p=obs.origin+(.25*1.1*np.where(ok[:,None],u,0)).cumsum(axis=0)
    p[~ok]=np.nan
    predictions=dict(gyro_fixed=(t,p),axis_fit=cardinal(v,pace),raw=raw,original=original)
    for k,out,log in variants(paths,v,model):
        if k=="original" and not (stats["unlinked"] or log["unlinked"]):
            np.testing.assert_allclose(original[1],out[1],atol=1.e-7,rtol=0,equal_nan=True)
        if k==choice:
            predictions[k]=out
            return predictions,stats,log
    raise ValueError("missing preselected controller")


def run():
    config,model=load()
    key=config["choice"]
    assert config["test"]==3
    rows=batches()[3]
    assert len(rows)==config["trips"]
    for item in ["Floor Plans.zip","IMU.zip","Ground Truths.zip"]:
        verify(ROOT/item)
    with ZipFile(ROOT/"Floor Plans.zip") as z:
        net=Network(json.loads(z.read("Floor Plans/FF_p3.json")),SCALE[3])
    paths=Paths(net)
    report=dict(area=3,seal=hashes(["seal.json"])["seal.json"],weights=config["weights"],
                primary=key,data={},total={},baselineMotion={},selectedMotion={},paired={})
    resamples,errors={},{}
    for n,(obs,y) in enumerate(read_walks(3,rows),1):
        predictions,orig,log=predict(obs,paths,model,key)
        add(report["baselineMotion"],orig)
        add(report["selectedMotion"],log)
        add(report["data"],dict(trips=1,all=len(y.use),used=int(y.use.sum()),
                                  anchorExtra=int((~y.use[2:]).sum())))
        inside={}
        for name,pred in predictions.items():
            d=distances(pred,y)
            inside[name]=d<=5
            errors.setdefault(name,[]).extend(d[np.isfinite(d)].tolist())
            r=evaluate(pred,y)
            r.pop("jump")
            r.update(extra(pred,y))
            assert r["hit5"]==int(inside[name].sum())
            add(report["total"].setdefault(name,{}),r)
            resamples.setdefault(name,[]).append([r["hit5"],r["marks"]])
        a,b=inside["original"],inside[key]
        gain,loss=int((b&~a).sum()),int((a&~b).sum())
        add(report["paired"],dict(gain=gain,loss=loss,better=int(gain>loss),worse=int(loss>gain),
                                  same=int(loss==gain)))
        resamples.setdefault("changePP",[]).append([gain-loss,len(a)])
        if n%10==0:
            print("completed",n,flush=True)
    assert report["data"]["trips"]==config["trips"]
    for name,r in report["total"].items():
        assert r["marks"]==report["data"]["used"]==len(errors[name])+r["missing"]
        r["errorCm50_90_95"]=[round(100*float(x)) for x in np.quantile(errors[name],[.5,.9,.95])] if errors[name] else None
    assert report["selectedMotion"]["fast"]==report["baselineMotion"]["shownFast"]==0
    report["interval"]={name:bootstrap(v) for name,v in resamples.items()}
    dest=HERE/"region-3.json"
    if dest.exists():
        assert json.loads(dest.read_text(encoding="utf8"))==report
    else:
        with dest.open("x",encoding="utf8",newline="\n") as out:
            json.dump(report,out,indent=2)
            out.write("\n")
    print(report["data"],report["paired"],report["interval"])
    print(report["total"][key],report["selectedMotion"])


if __name__=="__main__":
    run()
