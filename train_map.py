"""Train both map submodels from independent synthetic station simulations.

Run with --toy to generate three disposable buildings OR supply a private manifest.
This trainer cannot produce the proprietary station graph or its projection policy.
"""

import argparse
import csv
import json
import os
from pathlib import Path
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from demo_map import simulate
from map_core import design, heads, blend, infer, vectors, forest, observe


def dataset(manifest):
    """Read one NPZ per simulated walk. References are used only after inference."""
    groups = {"train": [], "valid": [], "test": []}
    sites, files = {}, set()
    root = manifest.resolve().parent
    with manifest.open(encoding="utf-8-sig", newline="") as handle:
        for item in csv.DictReader(handle):
            site = item["site"].strip().casefold()
            role = item["split"].strip()
            path = (root / item["file"]).resolve()
            if not site or role not in groups or sites.setdefault(site, role) != role:
                raise ValueError("invalid or overlapping site split")
            if path in files or not path.is_relative_to(root) or path.suffix.lower() != ".npz":
                raise ValueError("duplicate or invalid simulation file")
            files.add(path)
            groups[role].append(path)
    if not all(groups.values()):
        raise ValueError("train, valid and test buildings must be separate and nonempty")
    return groups


def read_rows(group):
    for src in group:
        if isinstance(src, tuple):
            yield simulate(*src)
        else:
            with np.load(src, allow_pickle=False) as data:
                yield dict(data)


def batches(group):
    for r in read_rows(group):
        truth = np.asarray(r["truth"], complex)
        if (len(truth) < 61 or truth.shape != r["raw"].shape
                or not np.isfinite(truth).all() or truth[0] != r["raw"][0]):
            raise ValueError("need >= 61 ticks and a common origin for truth and raw")
        x, v, cadence, support = design(r["raw"], r["steps"])
        y = 2 * abs(np.diff(truth, prepend=truth[0]))
        yield x, v, cadence, support, y, np.arange(len(y)), r["steps"]


def pile(group, rng=None):
    rows = []
    for x, v, cad, support, y, j, steps in batches(group):
        if rng is None:
            rows.append((x, v, cad, support, y, j))
            continue
        start = np.maximum(j-10, 0)
        cum, cnt = np.cumsum(y), np.nancumsum(steps)
        cnt = cnt - cnt[start]
        length = .5 * (cum - cum[start]) / np.maximum(cnt, 1)
        mask = (cnt >= 4) & (support > .4) & (length >= .15) & (length <= 1.35)
        t = rng.choice(j[1:], size=min(105, len(j)-1), replace=False)
        rows.append((x[t], np.clip(np.rint(10*y[t]), 0, 30).astype(int),
                     length[t].astype("f"), mask[t]))
    return tuple(map(np.concatenate, zip(*rows)))


def score(s,y,j):
    e=np.where(j==0,0.,s-y)
    d=np.cumsum(e)
    vals=[float(np.abs(e).mean())]
    for w in (10,30,60):
        vals.append(float(np.abs((d[w:]-d[:-w])[j[w:]>=w]).mean()/w))
    return float(np.dot(vals,[.15,.2,.30,.35]))


def fit_gait(rows, validation):
    rng = np.random.default_rng(12003)
    x, y, l, mask = pile(rows, rng)
    val = [pile(validation)]

    model=dict(center=x.mean(0,dtype=float).astype('f'),scale=np.maximum(x.std(0,dtype=float),.03).astype('f'))
    for name,h,w in [('A',x.shape[1],48),('B',48,24),('C',24,32)]:
        model[name]=rng.normal(0,(2./h)**.5,(h,w)).astype('f')
        model[name.lower()]=np.zeros(w,'f')
    model['c'][-1]=.65
    m={};u={};t=0
    best=np.inf
    for ep in range(1,17):
        ix=rng.permutation(len(x))
        for offset in range(0,len(ix),512):
            i=ix[offset:offset+512]
            p,w,(a,h,h2)=infer(x[i],model)
            p[np.arange(len(i)),y[i]]-=1
            g=np.column_stack([p,4*np.clip(w-l[i],-.3,.3)*mask[i]])/len(i)
            t+=1
            for key,z in [('C',h2),('B',h),('A',a)]:
                prev=(g@model[key].T)*(z>0) if key!='A' else None
                for k,grad in [(key,z.T@g),(key.lower(),g.sum(0))]:
                    m[k]=.9*m.get(k,0)+.1*grad
                    u[k]=.999*u.get(k,0)+.001*grad**2
                    model[k]-=.0025*(m[k]/(1-.9**t))/(np.sqrt(u[k]/(1-.999**t))+1.e-7)
                g=prev
        if ep not in (5,10,16):continue
        pred=[heads(v[0],model) for v in val]
        for imu in [0.,.15,.30]:
            for step in [0.,.15,.30]:
                scores=[score(blend(v,c,s,h,imu,step)['speed'],y0,j) for (_,v,c,s,y0,j),h in zip(val,pred)]
                row=dict(ep=ep,imu=imu,step=step,scores=scores,mean=float(np.mean(scores)))
                if row['mean']<best:
                    weights={k:v.copy() for k,v in model.items()}
                    choice=row;best=row['mean']
    return weights, choice


def label(p,o,ix,y):
    i=o['index']
    if not len(i):return
    x=vectors(p,o)
    j=i.searchsorted(ix,'right')-1
    valid=(j>=0)&(ix-i[j]<=3)
    k=j[valid];a=ix[valid]
    true=y[valid]-p[a]
    offset=o['z']-p[i]
    err=abs(offset[k]-true)
    # Use several possible ages of the previous usable fix during training.
    def util(e):return .36*(e<=3)+.16*(e<=5)-.075*np.minimum(18,e)
    costs=[]
    for back in (1,3,6):
        hold=np.where(k>=back,offset[np.maximum(0,k-back)],0.)
        costs.append(util(err)-util(abs(hold-true)))
    return x[k],np.mean(costs,axis=0)


def fixes(row):
    return {k: row[k] for k in ("index", "z", "acc")}


def observations(group):
    pairs = []
    for r in read_rows(group):
        i = r["index"]
        if len(i):
            pairs.append(label(r["raw"], fixes(r), i, r["truth"][i]))
    if not pairs:
        raise ValueError("training and validation both need location fixes")
    return tuple(map(np.concatenate, zip(*pairs)))


def train(X,y,path):
    model=HistGradientBoostingRegressor(max_iter=78,max_leaf_nodes=13,min_samples_leaf=85,
       l2_regularization=12.,learning_rate=.067,max_bins=90,early_stopping=False,random_state=1231).fit(X,y)
    rows=[];off=[0]
    for tree in model._predictors:
        a=tree[0].nodes
        rows.append(np.c_[a['feature_idx'],a['num_threshold'],a['left'],a['right'],a['value'],a['is_leaf']])
        off.append(off[-1]+len(a))
    np.savez_compressed(path,init=model._baseline_prediction.ravel(),rows=np.vstack(rows),offsets=np.array(off,dtype='i'),cols=X.shape[1])
    with np.load(path,allow_pickle=False) as data: net=dict(data)
    np.testing.assert_allclose(forest(net,X[:160]),model.predict(X[:160]),atol=1.e-7)


def run(groups, output):
    output.mkdir(parents=True, exist_ok=False)
    # No test trajectories are opened before the model and decisions are frozen.
    gait, choice = fit_gait(groups["train"], groups["valid"])
    np.savez(output/"gait.npz", **gait)
    path = output/"intake.npz"
    train(*observations(groups["train"]), path)
    with np.load(path, allow_pickle=False) as src:
        trees = dict(src)
    x, y = observations(groups["valid"])
    gains = forest(trees, x)
    grid = [-.20, -.10, -.05, 0., .05, .10]
    threshold = max(grid, key=lambda t: y[gains >= t].sum())
    cfg = {"imu": choice["imu"], "step": choice["step"],
           "epoch": choice["ep"], "threshold": threshold}
    (output/"choices.json").write_text(json.dumps(cfg, indent=2), encoding="utf8")
    speed_error, count, admitted = 0., 0, 0
    for r in read_rows(groups["test"]):
        pred, kept, _ = observe(r["raw"], r["steps"], fixes(r), (gait, trees, cfg))
        actual = 2 * abs(np.diff(r["truth"]))
        speed_error += abs(pred["speed"][1:] - actual).sum()
        count += len(actual)
        admitted += len(kept["index"])
    return dict(test_speed_mae_mps=round(float(speed_error/count), 6),
                accepted=admitted, ticks=count, **cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--toy", action="store_true")
    source.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.toy:
        groups = {role: [(b, i) for i in range(n)] for role, b, n in
                  [("train", "toy_a", 64), ("valid", "toy_b", 12), ("test", "toy_c", 12)]}
    else:
        groups = dataset(args.manifest)
    print(json.dumps(run(groups, args.out)))
