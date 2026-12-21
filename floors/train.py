"""Fit weak transition labels only on train. Tune on sparse validation checkpoints."""
import json
from pathlib import Path
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from tracking.source import SITE, YEAR
from .model import features, score, decode, infer

HERE = SITE / "floors_reproduction"


def data(part):
    assert part in ("train", "validation")
    for src in sorted((SITE / part).glob("*.npz")):
        with np.load(src) as r:
            y = r["POSI"]
        with np.load(SITE / "features" / src.name) as f:
            missing = not np.isfinite(f["p"]).any()
            obs = {k:f[k] for k in ["X","turn","valid","t"]}
        yield y, obs, missing


def examples():
    xs, ys, levels = [], [], []
    for y, obs, _ in data("train"):
        levels.extend(y[:,3])
        # Weak label on the past window's centre. No barometer used in supervision.
        j = np.searchsorted(y[:,0],obs["t"]-2.5)
        use = (j > 0) & (j < len(y)) & obs["valid"]
        i = j[use]
        label = np.sign(y[i,3]-y[i-1,3]).astype(int)
        xs.append(features(obs)[use])
        ys.append(label)
    return np.vstack(xs), np.concatenate(ys), np.unique(levels)


def train(x, y):
    rng = np.random.default_rng(992)
    ids = np.arange(len(y))
    pick = np.r_[ids[y!=0],rng.choice(ids[y==0], min((y==0).sum(), 2*(y!=0).sum()),replace=False)]
    scaler = StandardScaler().fit(x[pick])
    v = np.clip(scaler.transform(x[pick]), -5, 5)
    model = MLPClassifier(hidden_layer_sizes=(40, 16), random_state=992, max_iter=45,
                          batch_size=256, learning_rate_init=.002, alpha=.2)
    model.fit(v, y[pick])
    assert list(model.classes_) == [-1,0,1]
    w = dict(mean=scaler.mean_.tolist(),scale=scaler.scale_.tolist(),
             coef=[m.tolist() for m in model.coefs_], bias=[b.tolist() for b in model.intercepts_])
    assert np.max(abs(score(x[pick[:200]],w)-model.predict_proba(v[:200]))) < 1e-9
    return w


def validation(w):
    out=[]
    for y,obs,missing in data("validation"):
        t = obs["t"]
        j = np.searchsorted(t, y[1:,0], side="right")-1
        ok = (j>=0)&(y[1:,0]-t[j]<=.501)
        probs = score(features(obs), w)
        out.append((probs,obs["valid"], y, missing, j, ok))
    return out


def evaluate(val, levels, params=None):
    rows=[]
    for probs, valid, y, missing, j, ok in val:
        floor = y[0,3]
        if params:
            floor = decode(probs,valid,floor,levels,**params)[j]
        change = np.diff(y[:,3])!=0
        correct = ok & (floor==y[1:,3])
        rows.extend(zip(correct,change,np.full(len(correct),missing)))
    a,b,c = np.array(rows).T
    def m(mask):
        return dict(n=int(mask.sum()),correct=int(a[mask].sum()),
                    pct=round(100*float(a[mask].mean()),2) if mask.any() else None)
    return dict(all=m(a|~a),changes=m(b),no_pressure=m(c),changes_no_pressure=m(b&c))


def main():
    x, y, levels = examples()
    print(YEAR, x.shape, np.unique(y,return_counts=True),levels,flush=True)
    w=train(x,y)
    val=validation(w)
    print("start",evaluate(val,levels),flush=True)
    candidates=[]
    for threshold in (.4,.6,.8):
        for duration in (14,18,22,26) if YEAR=="2022" else (10,14,18,22):
            for gap in (2,5):
                par=dict(threshold=threshold,duration=duration,gap=gap)
                report=evaluate(val,levels,par)
                candidates.append((report["all"]["correct"],par,report))
    _,decision,best=max(candidates,key=lambda v:v[0])
    w["decision"]=decision
    print("best",decision,best,flush=True)
    metrics=dict(year=YEAR,train_rows=len(y),validation_recordings=len(val),
                 missing_pressure_recordings=sum(int(a[3]) for a in val),
                 levels=levels.tolist(), always_start=evaluate(val,levels),
                 validation=best,decision=decision,validation_candidates=len(candidates))
    HERE.mkdir(parents=True,exist_ok=True)
    for name,obj in [("weights",w),("metrics",metrics)]:
        (HERE/f"{name}_{YEAR}.json").write_text(json.dumps(obj,indent=2 if name=="metrics" else None,allow_nan=False)+"\n",encoding="utf8",newline="\n")


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
