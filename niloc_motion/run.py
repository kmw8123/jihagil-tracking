"""Train, select and freeze before reading any internal assessment sensors or labels."""
import json
import platform
import sys
import numpy as np
import scipy
import sklearn
import joblib
from sklearn.linear_model import Ridge
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits
from . import HERE,LOCAL,PARTS,SITES,prepare,write,digest,features

MODEL = LOCAL/"weights.joblib"
LOCK = HERE/"lock.json"
RESULT = HERE/"internal.json"


def metadata():
    return dict(sources=features.source() | {k:digest(HERE/k) for k in ("__init__.py","run.py")},
                caches={k:digest(LOCAL/f"{k}.json") for k in PARTS[:2]},
                versions=[platform.python_version(),np.__version__,scipy.__version__,
                          sklearn.__version__,joblib.__version__])


def read(part):
    group = prepare()[part]
    if part=="internal":
        check()
    meta = json.loads((LOCAL/f"{part}.json").read_text("utf8"))
    if meta["source"]!=features.source():
        raise ValueError("Regenerate features")
    for site,k,_ in group:
        p = LOCAL/f"{site}-{k}.npz"
        if digest(p)!=meta["files"][p.name]:
            raise ValueError("Unexpected feature data")
        with np.load(p,allow_pickle=False) as f:
            yield site,k,dict(f)


def truth(site,k,t):
    from niloc_source.walk import training_labels
    r = training_labels(site,k)
    if len(r)!=len(t)+1 or abs(r[0,0])>1.e-6 or np.max(abs(r[1:,0]-t))>=.0001:
        raise ValueError("Different second count or timestamps")
    z = r[:,1]+1j*r[:,2]
    return z[1:]-z[0]


def fit():
    x,y,prior = [],[],[]
    for site,k,row in read("fit"):
        z = truth(site,k,row["t"])
        local = np.diff(z,prepend=0j)*row["ref"].conj()
        x.append(row["x"])
        y.append(np.column_stack((local.real,local.imag)))
        prior.append(np.dot(row["v"],local))
    x,y = np.vstack(x),np.vstack(y)
    mean,std = x.mean(0),x.std(0).clip(.001)
    x = ((x-mean)/std).clip(-6.,6.)
    trees = ExtraTreesRegressor(n_estimators=64,max_depth=16,min_samples_leaf=10,
            max_features=32,random_state=2606,n_jobs=2).fit(x,y)
    linear = Ridge(alpha=300.).fit(x,y)
    print("Fit",len(y),"seconds",x.shape[1],"features",flush=True)
    return dict(direction=features.unit(sum(prior)),mean=mean,std=std,trees=trees,linear=linear)


def forecasts(weights,row):
    # This function sees neither a site ID nor any reference position.
    if set(row)!={"x","t","v","ref"}:
        raise ValueError("Expected sensor features only")
    x=((row["x"]-weights["mean"])/weights["std"]).clip(-6.,6.)
    def local(method):
        values=weights[method].predict(x)
        return values[:,0]+1j*values[:,1]
    prior=row["v"]*weights["direction"]
    trees,linear=local("trees"),local("linear")
    blend=.7*trees+.3*linear
    smooth=features.history(blend[:,None],3)[:,0]
    directions=dict(baseline=prior,linear=linear,trees=trees,blend=blend,
                    smooth=.45*blend+.55*smooth,conservative=.5*prior+.5*blend)
    return {key:row["ref"]*v for key,v in directions.items()}


def errors(estimate,reference):
    if estimate.shape!=reference.shape or not np.isfinite(estimate).all() or not np.isfinite(reference).all():
        raise ValueError("Missing estimate or measurement")
    delta = np.diff(reference,prepend=0j)
    drift = abs(estimate.cumsum()-reference)
    return dict(distance=drift,step=abs(estimate-delta),length=abs(abs(estimate)-abs(delta)),
                end=drift[-1],travel=abs(delta).sum())


def measure(groups):
    vectors = {k:np.concatenate([g[k] for g in groups]) for k in ("distance","step","length")}
    d = vectors["distance"]
    ends = np.array([g["end"] for g in groups])
    travel = sum(g["travel"] for g in groups)
    return dict(records=len(groups),seconds=len(d),pass3=int(sum(d<=3)),pass5=int(sum(d<=5)),
       rate3_pct=round(100*np.mean(d<=3),4),rate5_pct=round(100*np.mean(d<=5),4),
       step_vector_mae_m=round(vectors["step"].mean(),6),step_length_mae_m=round(vectors["length"].mean(),6),
       median_m=round(np.median(d),4),p90_m=round(np.quantile(d,.90),4),
       endpoint_mean_m=round(ends.mean(),5),endpoint_m_per_100m=round(100*sum(ends)/travel,5))


def evaluate(part,model,allow=None):
    results={}
    for site,k,row in read(part):
        # Generate estimates from the initial origin before loading supervision.
        predicted=forecasts(model,row)
        if allow:
            predicted={name:predicted[name] for name in allow}
        target=truth(site,k,row["t"])
        for name,step in predicted.items():
            results.setdefault(name,[]).append((site,errors(step,target)))
    return {site:{name:measure([g for s,g in runs if site=="all" or s==site])
                   for name,runs in results.items()} for site in (*SITES,"all")}


def rank(stats):
    return stats["pass5"],stats["pass3"],-stats["endpoint_mean_m"],-stats["step_vector_mae_m"]


def train():
    if LOCK.exists() or RESULT.exists():
        raise ValueError("Already frozen")
    prepare()
    before=metadata()
    model=fit()
    table=evaluate("selection",model)
    selected=max((k for k in table["all"] if k!="baseline"),key=lambda k:rank(table["all"][k]))
    if before!=metadata():
        raise ValueError("Study changed")
    joblib.dump(model,MODEL,compress=1)
    write(LOCK,dict(prerequisites=before,weights_sha256=digest(MODEL),selected=selected,selection=table))
    print("Selection",selected,table["all"]["baseline"],table["all"][selected],flush=True)


def check():
    info=json.loads(LOCK.read_text("utf8"))
    if info["prerequisites"]!=metadata() or digest(MODEL)!=info["weights_sha256"]:
        raise ValueError("Model or protocol changed")
    return info


def assess():
    if RESULT.exists():
        raise ValueError("Internal assessment already opened")
    info=check()
    sealed=digest(LOCK)
    model=joblib.load(MODEL)
    features.cache("internal")
    names=("baseline",info["selected"])
    table=evaluate("internal",model,names)
    check()
    if digest(LOCK)!=sealed:
        raise ValueError("Selection changed")
    write(RESULT,dict(frozen_sha256=sealed,selected=info["selected"],metrics=table))
    print("Internal",info["selected"],table["all"],flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        {"train":train,"assess":assess}[sys.argv[1]]()
