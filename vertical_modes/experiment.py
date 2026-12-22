"""Frozen protocol for physical acquisitions, without sliding windows."""
import argparse
from .prepare import (
    CACHE, ARCHIVE, OFFICIAL, ADVIO, REFERENCE, ROUTES, LABELS, Path, aicos,
    np, json, features, write, sha,
)
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
import joblib
import sklearn

MODEL=CACHE/"facility.joblib"
FREEZE=CACHE/"facility_freeze.json"
OPEN=CACHE/"facility_opened.json"
OUTPUT=CACHE/"facility_results.json"
HERE=Path(__file__).parent


def load(name):
    with np.load(CACHE/(name+".npz"),allow_pickle=False) as f:
        return dict(f)


def facility(y):
    return (np.array(y)+1)//2


def stats(y,pred):
    y,pred=np.asarray(y),np.asarray(pred)
    table=np.zeros((7,8),int)
    np.add.at(table,(y,pred),1)
    actual=y!=0
    detected=(pred!=0)&(pred!=7)
    right=detected&actual&(facility(y)==facility(pred))
    def metric(hits,mask):
        n=int(mask.sum())
        k=int((hits&mask).sum())
        return [k,n,round(100*k/n,2) if n else None]
    return dict(n=int(len(y)),confusion=table.tolist(),
                detection=metric(detected,actual),false_alarm=metric(detected,~actual),
                facility_if_detected=metric(right,actual&detected),
                facility_with_misses=metric(right,actual),
                direction_with_misses=metric(detected & (y%2==pred%2),actual),
                facility_and_direction=metric(y==pred,actual),
                all_labels=metric(y==pred,np.ones(len(y),bool)),unknown=int(sum(pred==7)))


def train_one(tr,aux,kind,exclude=None):
    cls=ExtraTreesClassifier if kind=="extra" else RandomForestClassifier
    model=cls(n_estimators=128,random_state=4212,min_samples_leaf=1,n_jobs=1,
              max_features="sqrt",class_weight="balanced")
    keep = np.ones(len(aux["y"]),bool) if exclude is None else aux["session"]!=exclude
    model.fit(np.vstack((tr["x"],aux["x"][keep])),np.concatenate((tr["y"],aux["y"][keep])))
    return model


def predict(model,x):
    if not len(x):
        return np.array([],int)
    pred=model.predict(x)
    pred[x[:,0]==0]=7
    return pred


def detect(p):
    """Pressure-only candidate generator. No reference or participant inputs."""
    p=p[p[:,1]>0]
    if len(p)<3:
        return []
    h=-8434.5*np.log(p[:,1]/p[0,1])
    runs=[]
    sign=0
    start=0
    stop=0
    for j in range(1,len(h)):
        delta=h[j]-h[j-1]
        step=int(np.sign(delta)) if abs(delta)>.075 else 0
        if sign and (step==-sign or p[j,0]-p[stop,0]>2.5):
            if (h[stop]-h[start])*sign>=2:
                runs.append((float(p[start,0]),float(p[stop,0])))
            sign=0
        if step:
            if not sign:
                sign=step
                start=j-1
            stop=j
    if sign and (h[stop]-h[start])*sign>=2:
        runs.append((float(p[start,0]),float(p[stop,0])))
    return runs


def pair(runs,intervals):
    candidates=[]
    for i,(a,b) in enumerate(intervals):
        for j,(u,v) in enumerate(runs):
            overlap=(min(b,v)-max(a,u))/(max(b,v)-min(a,u))
            if overlap>=.30:
                candidates.append((-overlap,i,j))
    mapping={}
    for _,i,j in sorted(candidates):
        if i not in mapping and j not in mapping.values():
            mapping[i]=j
    return mapping


def replay(train,aux,kind):
    # Leave the entire route out. Use non-overlapping raw pressure runs to segment.
    outputs=[]
    n_candidates=0
    count_extra=0
    for sid in ROUTES:
        model=train_one(train,aux,kind,sid)
        test=aux["session"]==sid
        y=aux["y"][test]
        intervals=list(zip(aux["start"][test],aux["end"][test]))
        known=predict(model,aux["x"][test])
        root=ADVIO/f"advio-{sid:02}"/"iphone"
        sensors=[np.loadtxt(root/f,delimiter=",") for f in ("accelerometer.csv","gyro.csv","barometer.csv")]
        runs=detect(sensors[2])
        x=[features(*(s[(s[:,0]>=a)&(s[:,0]<=b)] for s in sensors)) for a,b in runs]
        pred=predict(model,np.asarray(x))
        mapping=pair(runs,intervals)
        n_candidates+=len(runs)
        count_extra+=len(runs)-len(mapping)
        for j,gt in enumerate(y):
            outputs.append((gt,known[j],j in mapping,pred[mapping[j]] if j in mapping else 7))
    y,known,found,actual=np.asarray(outputs,dtype=int).T
    def report(mask):
        return dict(pressure_candidates_matched=int(found[mask].sum()),
                    total=int(mask.sum()),known_bounds=stats(y[mask],known[mask]),
                    automatic=stats(y[mask],actual[mask]))
    return dict(pressure_candidates=n_candidates,unmatched_candidates=count_extra,
                all=report(y>0),escalator=report(facility(y)==3))


def hashes():
    return {name:sha(path) for name,path in
        [("prepare",HERE/"prepare.py"),("experiment",HERE/"experiment.py"),
         ("advio_references",REFERENCE),("model",MODEL)]}


def train():
    if OPEN.exists():
        raise RuntimeError("Do not reuse the same held-out subjects for model tuning")
    tr,va,aux=[load(k) for k in ("train","validation","advio")]
    assert set(tr["subject"]).isdisjoint(va["subject"])
    reports={}
    models={}
    for kind in ("extra","forest"):
        model=train_one(tr,aux,kind)
        pred=predict(model,va["x"])
        reports[kind]=stats(va["y"],pred)
        models[kind]=model
    # Include all missed events and false detections, weight positive and other equally.
    def objective(k):
        r=reports[k]
        return r["facility_and_direction"][2]-r["false_alarm"][2]
    selected=max(reports,key=objective)
    joblib.dump(models[selected],MODEL,compress=3)
    cross=replay(tr,aux,selected)
    protocol=dict(dataset=OFFICIAL,sklearn=sklearn.__version__,labels=LABELS,
                  inventory=json.loads((CACHE/"counts.json").read_text()),validation=reports,
                  selected=selected,advio_route_replay=cross,hashes=hashes())
    write(FREEZE,protocol)
    print("validation",selected,reports[selected],flush=True)
    print("escalator",cross["escalator"],flush=True)


def test():
    protocol=json.loads(FREEZE.read_text())
    if protocol["hashes"]!=hashes() or sha(ARCHIVE)!=protocol["dataset"]:
        raise ValueError("Frozen code, model, data or reference has changed")
    with OPEN.open("x",encoding="utf8") as f:
        json.dump(protocol["hashes"],f)
    aicos("final")
    model=joblib.load(MODEL)
    tr,va,te=[load(k) for k in ("train","validation","final")]
    assert set(te["subject"]).isdisjoint(set(tr["subject"])|set(va["subject"]))
    pred=predict(model,te["x"])
    pressure=te["x"][:,24]>0
    y=te["y"]
    protocol["test"]={k:stats(y[m],pred[m]) for k,m in [
        ("all",y>=0),("pressure",pressure),("no_pressure",~pressure),
        ("stairs",facility(y)==1),("elevator",facility(y)==2)]}
    protocol["groups"]={k:dict(subjects=len(set(d["subject"])),events=len(d["y"]),
                       class_counts=np.bincount(d["y"],minlength=7).tolist())
                       for k,d in zip(["train","validation","final"],[tr,va,te])}
    write(OUTPUT,protocol)
    print("test",protocol["test"]["all"])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=("train","test"))
    {"train":train,"test":test}[cli.parse_args().action]()
