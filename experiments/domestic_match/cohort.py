"""Private archive loader and disjoint folds. No measured test poses in inference."""
from itertools import permutations
import hashlib,json
import numpy as np
from recorder.trajectory import io
from experiments.domestic import engine, kinetics
from . import labels
from experiments.domestic_planar.geometry import load_plan
from .inputs import read_inputs

def read(manifest,root,verify=False):
    registry=read_inputs(manifest)
    examples,features,fixes={}, {}, {}
    for k,row in registry.items():
        site,path=row.site,row.path
        a=labels.arrays(path)
        if not a["complete"]:
            if row.role!="interrupted":
                raise ValueError("Incomplete input")
            continue
        if row.role=="interrupted":
            raise ValueError("Expected the original interrupted control")
        src,=io.sources(path)
        _,g,_,_,_=io.read(src,io.metadata(src))
        fixes[k]=np.c_[g["location_t_ns"],g["location_recv_ns"],g["location"]]
        a["site"]=site
        a["origin"]=row.start
        a["role"]=row.role
        examples[k]=a
        t=a["t"]
        signals=[a[f][a[f][:,1]<=t[-1]*1.e9] for f in ("acc","gyro","baro")]
        x=engine.front(*signals,t,row.register_at)
        x["slow"]=kinetics.body(signals[0],signals[1],t,x["head"],engine.motion.LAG)
        features[k]=x
    if len({a["digest"] for a in examples.values()})!=len(examples):
        raise ValueError("Repeated input")
    maps,plans={},{}
    if verify:
        anchors=json.loads((root/"anchors/scores.json").read_text(encoding="utf8"))["maps"]
        layouts=json.loads((root/"planar/scores.json").read_text(encoding="utf8"))["maps"]
    for key in sorted({a["site"] for a in examples.values()}):
        name={"central":"euljiro","sillim":"sillim"}.get(key)
        file=root/"anchors"/("central/"+name+"/walk.json" if name else key+".json")
        maps[key]=json.loads(file.read_text(encoding="utf8"))
        raster=root/"planar"/(key+".npz")
        if verify and (hashlib.sha256(file.read_bytes()).hexdigest()!=anchors[key]["sha256"]
                       or hashlib.sha256(raster.read_bytes()).hexdigest()!=layouts[key]):
            raise ValueError("Map changed since control")
        plans[key]=load_plan(raster)
    return examples,features,fixes,maps,plans

def folds(raw):
    def group(*roles):
        return tuple(k for k,a in raw.items() if a["role"] in roles)
    yield "fixed",group("train"),group("val"),group("test","recent"),False
    sites=sorted({a["site"] for a in raw.values()})
    if len(sites)<3:
        raise ValueError("Three or more stations required")
    priority=sorted(sites,key=lambda s:(s!="sillim",s!="skku",s))
    for site,valid in permutations(sites,2):
        def select(group):
            return tuple(k for k,a in raw.items() if a["site"] in group)
        yield (site+"/"+valid,select(set(sites)-{site,valid}),select([valid]),select([site]),
               valid==next(s for s in priority if s!=site))

def fit(raw,x,train,val,test):
    groups=[{raw[k]["site"] for k in keys} for keys in (train,val,test)]
    if (any(not g for g in groups) or sum(map(len,groups))!=len(set.union(*groups))
            or set(train)|set(val)|set(test)!=set(raw)):
        raise ValueError("Empty or overlapping site partitions")
    return engine.Pedestrian.train({k:raw[k] for k in train},{k:x[k] for k in train})

def level_walk(a,start):
    """Offline only. Identical to the planar evaluation stratum."""
    b=a["baro"]
    t=a["t"]
    h=a["h"]
    ids=a["ids"]
    gh=np.interp(t,b[:,0]/1e9,-8434.5*np.log(b[:,2]/b[0,2]),left=np.nan,right=np.nan)
    idx=int(start*2)
    mask=np.zeros(len(t),bool)
    for k in range(max(idx+1,4),len(t)-4):
        r=slice(k-4,k+5)
        mask[k]=(ids[idx]>=0 and np.all(ids[r]==ids[idx]) and
                 np.ptp(h[r])<=.65 and np.ptp(gh[r])<=.8 and
                 abs(a["ref"][k+2]-a["ref"][k-2])>=.5)
    return mask[5:]
