"""Research-only IMU mode recognition. No raw or trained data in the repository."""
from __future__ import annotations
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import urllib.request
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("JIHAGIL_DATA", ROOT.parent / "station-guide/research/tracking-95-cache"))
CACHE = (BASE / "activity").resolve()
if CACHE == ROOT or ROOT in CACHE.parents:
    raise ValueError("The activity cache must be outside this repository")
REVISION = "348768b8034ccd7d01d696cd62cc1d673a34a186"
URL = f"https://codeload.github.com/AZI350/Smartphone-IMU-Three-Positions-Dataset/zip/{REVISION}"
ZIP_SHA = "23a22d5afe1ca00c012f9725f924d88292aec6f64936fd5255ae2e0930937716"
ZFILE = CACHE / "dataset.zip"
WEIGHTS = CACHE / "mode_weights.json"
LOCK = CACHE / "activity_freeze.json"
RESULT = CACHE / "activity_report.json"
LABELS = ("standing","walking","running")
CARRY = ("hand","pants_pocket")
WINDOW_MS = 3000
SEED = 3851


def write(file, doc):
    file.write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def digest(file):
    return sha256(file.read_bytes()).hexdigest()


def fetch():
    CACHE.mkdir(exist_ok=True, parents=True)
    if not ZFILE.exists():
        temp = ZFILE.with_suffix(".partial")
        with urllib.request.urlopen(URL, timeout=120) as response, temp.open("wb") as f:
            for chunk in iter(lambda: response.read(131072), b""):
                f.write(chunk)
                if f.tell() > 100_000_000:
                    raise ValueError("Unexpected download size")
        if digest(temp) != ZIP_SHA:
            raise ValueError("Check source archive version and checksum")
        temp.replace(ZFILE)
    if digest(ZFILE) != ZIP_SHA:
        raise ValueError("Wrong dataset version")


def split(participant):
    # One split per person, before opening data, grouping positions and repetitions.
    return {4:"validation",0:"test"}.get(participant % 5,"train")


def partitions(z):
    by_split = {name:[] for name in ("train","validation","test")}
    seen = {}
    for item in sorted(z.infolist(), key=lambda e:e.filename):
        tokens = item.filename.split("/")
        if len(tokens)!=5 or not tokens[1].startswith("participant_"):
            continue
        _, person, position, mode, file = tokens
        if position not in CARRY or mode not in LABELS or not file.endswith(".csv"):
            continue
        subject = int(person.removeprefix("participant_"))
        part = split(subject)
        file_id = (item.file_size, item.CRC)
        if seen.setdefault(file_id, part) != part:
            raise ValueError("Duplicate file across splits")
        by_split[part].append((subject, position, LABELS.index(mode), item.filename))
    if [len({x[0] for x in rows}) for rows in by_split.values()] != [22,7,7]:
        raise ValueError("Unexpected participant split")
    return by_split


def read_trial(raw, expected):
    rows = csv.DictReader(raw.decode("utf-8-sig").splitlines())
    columns = ["elapsedMillis"] + [dev+axis for dev in ("accelerometerAcceleration","gyroRotation")
                                   for axis in "XYZ"]
    values = []
    for row in rows:
        if row["actionKeyword"] != expected:
            raise ValueError("Source annotations disagree")
        values.append([float(row[c]) for c in columns])
    a = np.array(values)
    if not np.isfinite(a).all() or np.any(np.diff(a[:,0]) < 0):
        raise ValueError("Invalid sample order or value")
    return a


def features(samples):
    """One 3s history on 50 Hz grid. Last observation only, no future sample."""
    if samples.shape != (150, 6):
        raise ValueError("Expected 150 rows of accelerometer xyz then gyro xyz")
    acc, gyr = samples[:, :3], samples[:, 3:]
    mag = lambda a: np.linalg.norm(a, axis=1)
    gravity = acc.mean(axis=0)
    up = gravity / max(1e-6,np.linalg.norm(gravity))
    vertical = acc @ up
    signals = np.column_stack((mag(acc),mag(gyr), vertical,mag(acc-vertical[:,None]*up),
                               mag(np.diff(acc,axis=0,prepend=acc[:1])),
                               mag(np.diff(gyr,axis=0,prepend=gyr[:1]))))
    centered = signals - signals.mean(axis=0)
    stats = [signals.mean(axis=0),signals.std(axis=0),np.mean(abs(np.diff(signals,axis=0)),axis=0)]
    stats.extend(np.quantile(signals,[.05,.50,.95],axis=0))
    for lag in (10,15,20,25,30,35,40,50,60):
        stats.append(np.mean(centered[:-lag]*centered[lag:],axis=0) /
                     np.maximum(1e-7,signals.var(axis=0)))
    fft = np.abs(np.fft.rfft(centered*np.hanning(len(signals))[:,None], axis=0))**2
    total = fft[1:].sum(axis=0)+1e-8
    for lo, hi in ((1,4),(4,7),(7,10),(10,14),(14,20),(20,31),(31,76)):
        stats.append(fft[lo:hi].sum(axis=0)/total)
    stats.append(1+np.argmax(fft[1:19],axis=0))
    return np.concatenate(stats)


def windows(trial):
    start = int(trial[0,0])
    for end in range(start+WINDOW_MS, int(trial[-1,0])+1, WINDOW_MS):
        t = end - np.arange(149,-1,-1)*20
        j = np.searchsorted(trial[:,0], t, side="right") - 1
        fresh = (j>=0) & (t-trial[j,0] <= 120)
        if fresh.mean() < .90:
            yield None
            continue
        # Hold the last actual sample only. A stale interval never looks ahead.
        yield features(trial[j,1:])


def dataset(part):
    x, y, person, carry, usable = [], [], [], [], []
    with zipfile.ZipFile(ZFILE) as z:
        rows = partitions(z)[part]
        for pid, pos, label, name in rows:
            raw = read_trial(z.read(name),LABELS[label])
            for feat in windows(raw):
                usable.append(feat is not None)
                x.append(feat if feat is not None else np.zeros(138))
                y.append(label)
                person.append(pid)
                carry.append(pos)
    return (np.vstack(x),np.asarray(y),np.asarray(person),np.asarray(carry),np.asarray(usable),len(rows))

def fit(x,y):
    from sklearn.ensemble import ExtraTreesClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler().fit(x)
    norm = {"mean":scaler.mean_.tolist(), "std":scaler.scale_.tolist()}
    z = scaler.transform(x)
    lr = LogisticRegression(C=.10,max_iter=1000,class_weight="balanced").fit(z,y)
    yield ({"kind":"logistic", **norm,
            "coef":[lr.coef_.T.tolist()], "bias":[lr.intercept_.tolist()]},
           lambda v: lr.predict(scaler.transform(v)))
    tree = ExtraTreesClassifier(n_estimators=128,min_samples_leaf=3,max_features="sqrt",
                                random_state=SEED,class_weight="balanced",n_jobs=1).fit(x,y)
    forest = []
    for est in tree.estimators_:
        t = est.tree_
        prob = t.value[:,0,:] / t.value[:,0,:].sum(axis=1, keepdims=True)
        forest.append([t.children_left.tolist(),t.children_right.tolist(),t.feature.tolist(),
                       t.threshold.tolist(),prob.tolist()])
    yield {"kind":"extra_trees","forest":forest},tree.predict
    net = MLPClassifier(hidden_layer_sizes=(24,),activation="relu",solver="lbfgs",
                        alpha=2.,max_iter=400,random_state=SEED).fit(z,y)
    yield ({"kind":"mlp", **norm, "coef":[v.tolist() for v in net.coefs_],
            "bias":[v.tolist() for v in net.intercepts_]},
           lambda v: net.predict(scaler.transform(v)))


def predict(x,w):
    if w["kind"]=="extra_trees":
        probs = np.zeros((len(x),len(LABELS)))
        x = x.astype("f4")
        for left,right,feature,cut,p in w["forest"]:
            for i,v in enumerate(x):
                node = 0
                while left[node]>=0:
                    node = left[node] if float(v[feature[node]])<=cut[node] else right[node]
                probs[i] += p[node]
        return probs.argmax(axis=1)
    v = (x-w["mean"])/w["std"]
    for i,(matrix,bias) in enumerate(zip(w["coef"],w["bias"])):
        v = v @ matrix + bias
        if i+1 < len(w["coef"]):
            v = np.maximum(0,v)
    return v.argmax(axis=1)


def metrics(data,guess):
    _, y, pid, pos, ok, count = data
    guessed = np.where(ok,guess,len(LABELS))
    def score(mask):
        c = np.zeros((3,4),dtype=int)
        np.add.at(c,(y[mask],guessed[mask]),1)
        f1 = 2*np.diag(c)/np.maximum(1,c.sum(axis=1)+c[:,:3].sum(axis=0))
        return {"n":int(mask.sum()),"correct":int(np.trace(c)),
                "accuracy":float(np.trace(c)/mask.sum()),"macro_f1":float(f1.mean()),
                "confusion":c.tolist()}
    subjects = np.unique(pid)
    return {"participants":len(subjects),"sessions":count,"unavailable":int((~ok).sum()),
            "overall":score(np.ones(len(y),bool)),
            "participant_mean_accuracy":float(np.mean([(guessed[pid==i]==y[pid==i]).mean() for i in subjects])),
            **{p:score(pos==p) for p in CARRY}}


def train():
    if (CACHE/"test_opened.json").exists():
        raise RuntimeError("This cache already consumed the holdout")
    fetch()
    tr = dataset("train")
    va = dataset("validation")
    x,y,_,_,ok,_ = tr
    majority = int(np.bincount(y[ok]).argmax())
    reports,weights = {},{}
    for w,native in fit(x[ok],y[ok]):
        pred = predict(va[0],w)
        if not np.array_equal(native(va[0]),pred):
            raise ValueError("Export and library predictions differ")
        reports[w["kind"]] = metrics(va,pred)
        weights[w["kind"]] = w
    def criterion(kind):
        rep=reports[kind]
        return rep["overall"]["macro_f1"],min(rep[p]["macro_f1"] for p in CARRY)
    selected = max(reports,key=criterion)
    write(WEIGHTS,weights[selected])
    report = dict(dataset_revision=REVISION,dataset_sha256=ZIP_SHA,seed=SEED,
                  labels=LABELS,positions=CARRY,window_ms=WINDOW_MS,
                  train={"sessions":tr[-1],"participants":len(np.unique(tr[2])),
                         "windows":len(y),"unavailable":int((~ok).sum()),
                         "counts":np.bincount(y).tolist()},
                  validation=reports,selected=selected,majority_class=majority,
                  script_sha256=digest(Path(__file__)),weights_sha256=digest(WEIGHTS))
    write(LOCK,report)
    print("train",report["train"])
    for k,v in reports.items():
        print(k,v["overall"])
    print("Selected",selected)


def test():
    report = json.loads(LOCK.read_text(encoding="utf-8"))
    if (report["script_sha256"]!=digest(Path(__file__)) or
        report["dataset_sha256"]!=digest(ZFILE) or report["weights_sha256"]!=digest(WEIGHTS)):
        raise ValueError("Code, data or weights changed after validation")
    with (CACHE/"test_opened.json").open("x",encoding="utf-8") as f:
        json.dump({"weights_sha256":report["weights_sha256"]},f)
    te = dataset("test")
    report["test"] = metrics(te,predict(te[0],json.loads(WEIGHTS.read_text(encoding="utf-8"))))
    report["baseline"] = metrics(te,report["majority_class"])
    write(RESULT,report)
    print(json.dumps(report["test"],indent=2))
    print("Baseline",report["baseline"]["overall"])


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("fetch","train","test"))
    args=parser.parse_args()
    if args.action=="train":
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            train()
    else:
        {"test":test,"fetch":fetch}[args.action]()
