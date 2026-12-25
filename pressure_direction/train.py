"""Train on phone records only. No raw samples or personal keys in the report."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from .source import APP, bins, phone_streams

ROOT = Path(__file__).resolve().parent
OUTPUT = APP / "artifacts/line1/dec25/pressure-model"
CONFIGS = {"bar2": (4, False), "bar4": (8, False), "joint4": (8, True)}
FORCE = 0.65


def windows(p, a, g, width, imu):
    # A feature at index i only uses [i-width, i] inclusive.
    end = np.arange(width+1, len(p))
    rows = end[:, None] + np.arange(-width, 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        h = -8434.5 * np.log(p[rows] / p[rows[:, :1]])
        d = np.diff(h, axis=1)
        feats = [h[:, -1], h[:, -1]-h[:, -3], h[:, width//2],
                 np.std(d, axis=1), np.abs(d).sum(axis=1), np.ptp(h, axis=1),
                 np.median(d, axis=1), np.mean(h, axis=1)]
        feats.extend(d.T)
        if imu:
            for values in (a, g):
                t = values[rows[:, 1:]]
                feats.extend([t.mean(axis=1), t.std(axis=1), t.max(axis=1),
                              np.median(t, axis=1), t[:, -2:].mean(axis=1)])
        x = np.stack(feats, axis=1)
    return end, x


def make_data():
    for person, fold, carry, kind, sign, end, p, a, g in phone_streams():
        n = int(np.floor(end*2))
        series = [bins(raw, n, mode, []) for raw, mode in zip((p,a,g), "PAG")]
        yield (person, fold, carry, kind, sign, n,
               {k: windows(*series, *c) for k,c in CONFIGS.items()})


def train(data, key):
    xx, yy, weights = [], [], []
    for _, fold, _, _, sign, _, ds in data:
        if fold == 5:
            continue
        _, x = ds[key]
        valid = x[np.isfinite(x).all(axis=1)]
        if len(valid):
            xx.append(valid)
            yy.extend([sign]*len(valid))
            weights.extend([1/len(valid)]*len(valid))
    y = np.array(yy)
    w = np.array(weights)
    for sign in (-1, 0, 1):
        w[y == sign] /= w[y == sign].sum()
    clf = ExtraTreesClassifier(n_estimators=96, max_depth=8, min_samples_leaf=16,
                               random_state=20261225, n_jobs=1)
    clf.fit(np.vstack(xx), y, sample_weight=w*len(w)/3)
    assert clf.classes_.tolist() == [-1,0,1]
    return clf, {"windows":len(w), "records":len(xx)}


def infer(clf, x):
    valid = np.isfinite(x).all(axis=1)
    pred = np.full(len(x), 3, dtype=int)  # missing
    if valid.any():
        if clf is None:
            u, v = x[valid, 0], x[valid, 1]
            pred[valid] = np.where((abs(u) >= .5) & (np.sign(u)*v >= .12), np.sign(u), 0)
        else:
            pr = clf.predict_proba(x[valid])
            pred[valid] = np.where(pr.max(axis=1) >= FORCE, pr.argmax(axis=1)-1, 2)
    return pred


def evaluate(data, clf, key):
    def add(rows, t, y, pred):
        for name in rows:
            c = scores.setdefault(name, {}).setdefault(t, Counter())
            c["n"] += 1
            c["ok" if pred==y else "missing" if pred==3 else "abstain" if pred==2
              else "false_rise_fall" if y==0 else "reverse" if pred==-y else "flat"] += 1
    scores = {}
    for _, fold, carry, kind, y, n, ds in data:
        if fold != 5:
            continue
        end, x = ds[key]
        pred = infer(clf, x)
        rows = ["total", "vertical" if y else "level", kind, "carry_"+carry]
        for t, i in (("5s",10), ("last",n)):
            add(rows, t, y, int(pred[i-end[0]]) if len(end) and end[0] <= i <= n else 3)
        # Count episodes only, never collapse repeated overlapping windows into trials.
        for name in rows:
            c = scores[name].setdefault("alerts", Counter())
            c["n"] += 1
            rise = np.isin(pred, [-1,1])
            c["no_observation"] += int(not np.any(pred != 3))
            c["alert"] += int(rise.any())
            c["twice"] += int(np.any(rise[1:] & (pred[1:]==pred[:-1])))
            if y:
                c["reverse"] += int(np.any(pred == -y))
                c["correct_only"] += int(np.any(pred==y) and not np.any(pred == -y))
    return scores


def package(clf):
    forest = []
    for t in clf.estimators_:
        tr = t.tree_
        values = tr.value[:,0,:]
        prob = values/values.sum(axis=1,keepdims=True)
        forest.append([[int(f),float(h),int(l),int(r),*v.tolist()] for f,h,l,r,v in
                       zip(tr.feature,tr.threshold,tr.children_left,tr.children_right,prob)])
    return {"width":4,"minimum":FORCE,"forest":forest}


def write(path, data):
    b = (json.dumps(data,sort_keys=True,ensure_ascii=False,separators=(",",":"))+"\n").encode()
    if path.exists():
        assert path.read_bytes() == b, path
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open("xb") as f:
            f.write(b)
    return sha256(b).hexdigest()


def main():
    data = list(make_data())
    a = {r[0] for r in data if r[1]!=5}
    b = {r[0] for r in data if r[1]==5}
    assert len(data)==1340 and a.isdisjoint(b) and a and b
    obj = {"people":[len(a),len(b)],"activities":[sum(r[1]!=5 for r in data),sum(r[1]==5 for r in data)],
           "versions":[np.__version__,sklearn.__version__],"models":{}, "source":{}}
    for f in ["source.py", "train.py", "PLAN.md"]:
        obj["source"][f] = sha256((ROOT/f).read_text(encoding="utf8").encode()).hexdigest()
    print(obj["activities"], obj["people"])
    for key in ["threshold",*CONFIGS]:
        clf, info = (None,{}) if key=="threshold" else train(data, key)
        if key=="bar2":
            obj["localDigest"] = write(OUTPUT/"bar2.json", package(clf))
        info["scores"] = evaluate(data, clf, key if clf else "bar2")
        obj["models"][key] = info
        print(key, info["scores"]["vertical"]["5s"],info["scores"]["level"]["alerts"])
    print(write(ROOT/"scores.json",obj))


if __name__=="__main__":
    main()
