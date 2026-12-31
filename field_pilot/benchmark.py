"""Anonymous normal equations plus shuffled 10-second sums. No location or session timeline."""
from pathlib import Path
import argparse
import json
import numpy as np
from .experiment import stats

PACK = Path(__file__).resolve().parents[1] / "benchmarks" / "pilot"
FEATURES = ["cnn", "gait_minus_cnn", "cadence", "confidence", "abs_pressure_rate"]


def export(manifest, out):
    """Local-only for the locked, fully observed IMU experiment. Review before sharing."""
    from .experiment import read_split, read_walk, observations, candidates
    from recorder.trajectory import io
    rows=read_split(manifest)
    seen=set()
    sets={"train":[], "val":[], "test":[]}
    for r in rows:
        w=read_walk(r,seen,False)
        if w is None:continue
        if not w['valid'].all():raise ValueError("Use the full experiment for dropouts")
        if r["split"]=="test":
            src,=io.sources(r["file"])
            meta=io.metadata(src)
            if meta["platform"]!="ios":raise ValueError("Expected iOS for delay ablation")
            w["old"]=observations(io.read(src,meta)[0],meta["duration_ns"],"android")[0][:,0]
        sets[r["split"]].append(w)
    pairs=np.vstack([np.c_[w["x"],w["y"]][np.isfinite(w["y"])] for w in sets["train"]])
    x=pairs[:,:5]
    residual=pairs[:,5]-x[:,0]
    centered=x-x.mean(0)
    # Sufficient statistics: no individual training examples.
    out.mkdir(exist_ok=False,parents=True)
    np.savez_compressed(out/"train.npz",n=len(x),mu=x.mean(0),gram=centered.T@centered,
                        cross=centered.T@(residual-residual.mean()),offset=residual.mean())
    models=candidates(sets["train"])
    for role in ("val","test"):
        batches=[]
        for w in sets[role]:
            for m in models.values():
                if not m:continue
                u=w["x"]
                d=u[:,0]+m["mix"]*((u-m["mu"])/m["sigma"]@m["beta"]+m["offset"])
                if np.any((d<0)|(d>3)):raise ValueError("Active clipping requires a full replay")
            y=np.c_[w["x"], w["y"]]
            if role=="test":y=np.c_[y,w["old"]]
            sums=np.lib.stride_tricks.sliding_window_view(y,10,axis=0).sum(-1)
            batches.append(sums[np.isfinite(sums).all(1)])
        a=np.concatenate(batches)
        np.random.default_rng(1301).shuffle(a)
        np.savez_compressed(out/(role+".npz"),sums=np.round(a,8))


def learn(pack, penalties=(.1,1.), blends=(.5,1.)):
    with np.load(pack/"train.npz",allow_pickle=False) as z:
        n=int(z["n"])
        gram=z["gram"]
        sigma=np.sqrt(gram.diagonal()/n).clip(.05)
        cov=gram/sigma[:,None]/sigma[None,:]
        models={"cnn":{}, "gait":{}}
        for l2 in penalties:
            beta=np.linalg.solve(cov+n*l2*np.eye(5),z["cross"]/sigma)
            for mix in blends:
                models[f"ridge_{l2}_{mix}"]=dict(mu=z["mu"].tolist(),sigma=sigma.tolist(),
                        beta=beta.tolist(),offset=float(z["offset"]),mix=mix)
        return models


def distance_error(data,name,model):
    if name=="old":return data[:,6]-data[:,5]
    err=data[:,0]-data[:,5]
    if name=="cnn":return err
    if name=="gait":return err+data[:,1]
    normalized=(data[:,:5]-10*np.asarray(model["mu"]))/model["sigma"]
    return err+model["mix"]*(normalized@model["beta"]+10*model["offset"])


def run(out, pack=PACK, *, verify=True, validation_only=False, model=None):
    out=Path(out)
    out.mkdir(exist_ok=False,parents=True)
    if model is not None:
        if validation_only:raise ValueError("Choose train or model evaluation")
        locked=json.loads(Path(model).read_text(encoding="utf8"))
        if locked["feature_order"]!=FEATURES:raise ValueError("Incompatible features")
        best=locked["selected"]
        models={"cnn":{}, "gait":{}, **locked["models"]}
    else:
        models=learn(pack)
        with np.load(pack/"val.npz",allow_pickle=False) as z:val=z["sums"]
        losses={k:float(abs(distance_error(val,k,m)).mean()) for k,m in models.items()}
        best=min(losses,key=losses.get)
        locked=dict(selected=best,models={best:models[best]},validation=losses,feature_order=FEATURES)
    (out/"fit.json").write_text(json.dumps(locked,indent=2),encoding="utf8")
    if validation_only:
        report=dict(selected=best,validation=losses)
        (out/"result.json").write_text(json.dumps(report,indent=2),encoding="utf8")
        print(report)
        return report
    with np.load(pack/"test.npz",allow_pickle=False) as z:test=z["sums"]
    results={k:stats(distance_error(test,k,models.get(k))) for k in ("old","cnn","gait",best)}
    report=dict(selected=best,metrics=results,unit="overlapping 10s weak horizontal distance")
    (out/"result.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    if verify:
        frozen=json.loads(Path(__file__).with_name("model.json").read_text(encoding="utf8"))
        for k,v in frozen["models"][best].items():
            np.testing.assert_allclose(models[best][k],v,atol=1e-11,rtol=0)
        if (results[best]['n'],results[best]['hits'],results['old']['hits'])!=(105,96,84):
            raise AssertionError('Pilot regression')
    print(results)
    return report


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--export",type=Path,help="Local walk.v2 manifest for a new summary pack")
    cli.add_argument("--validation-only", action="store_true")
    cli.add_argument("--model",type=Path,help="A fitted pilot fit.json")
    args=cli.parse_args()
    if args.export:export(args.export,args.out)
    else:run(args.out,validation_only=args.validation_only,model=args.model)
