"""Fit speed and stride on held-apart recordings. No external model files."""
import numpy as np
from .motion import LAG, integrate, labels

def activity(x):
    # Short vs long motion windows separate a pause from a slow walking rhythm.
    return np.clip((.65*x[:,0]+.35*x[:,5]-.4)/.85,0,1)

def climbing(x):
    return np.clip((x[:,21]-.09)/.18,0,1)

def quiet(x):
    return (x[:,0]<.8)&(x[:,5]<.8)&(x[:,21]>.14)&(x[:,21]<.42)

def design(x, pressure, detailed):
    a=activity(x)
    f=np.clip(x[:,15],1.35,2.35)
    h=climbing(x) if pressure else np.zeros(len(a))
    parts=[a*f*(1-h),a*f*h,1-a]
    if detailed:
        parts.extend([a*(f-1.8),a*h*(f-1.8),a*np.clip(x[:,10]-.25,-.2,.5),
                      a*np.clip(x[:,16]-2.,-1.5,1.5),a*(x[:,18]-1),
                      a*np.clip(x[:,0]-2,-1,1)])
    return np.array(parts).T

class Stride:
    def __init__(self, kind="stride"):
        self.kind=kind

    def fit(self,x,y):
        if self.kind=="tree":
            from sklearn.ensemble import ExtraTreesRegressor
            self.forests=ExtraTreesRegressor(n_estimators=96,min_samples_leaf=6,
                n_jobs=1,random_state=71,max_features=.72).fit(x,y)
            return self
        m=design(x,self.kind!="cadence",self.kind=="ridge")
        w=np.ones(len(y))
        for _ in range(4):
            p=m.T*w
            self.beta=np.linalg.solve(p@m+np.diag([.1,.1,1.]+[8.]*(m.shape[1]-3)),p@y)
            w=np.minimum(1,.22/np.maximum(.001,abs(y-m@self.beta)))
        return self

    def predict(self,x):
        if self.kind=="tree":
            return self.forests.predict(x)
        return np.clip(design(x,self.kind!="cadence",self.kind=="ridge")@self.beta,0,2.6)

def build(raw,X,train):
    """Speed labels from single continuous AR segments of training sites only."""
    rows=[]
    for tag in train:
        a=raw[tag]
        if not a["complete"]:
            raise ValueError("Interrupted data")
        y=labels(a)
        h=a["h"]
        dz=np.full_like(h,np.nan)
        s=a["ids"]
        dz[2:-2]=np.where((s[4:]==s[:-4])&(s[4:]>=0),(h[4:]-h[:-4])*.5,np.nan)
        keep=np.isfinite(y)&(y<=3.5)
        rows.append(np.c_[X[tag]["now"],X[tag]["late"],y,dz][keep])
    z=np.concatenate(rows)
    return *np.split(z[:,:-2],2,axis=1),z[:,-2],z[:,-1]

def fit(batch,kinds=("cadence","stride","ridge","tree")):
    x0,x1,y,dz=batch
    # Estimate horizontal / barometric speed only where the training AR also
    # reports sustained travel in the same vertical direction.
    mask=quiet(x1)&(dz*np.sign(x1[:,22])>.12)&(abs(dz-x1[:,22])<.18)
    ratio=float(np.median(y[mask]/x1[mask,21])) if sum(mask)>=8 else None
    models={kind:[Stride(kind).fit(x,y) for x in (x0,x1)] for kind in kinds}
    return models,ratio,int(sum(mask))

def speeds(models,x):
    pairs={kind:[m.predict(x[k]) for k,m in zip(("now","late"),parts)]
           for kind,parts in models.items()}
    if {"stride","ridge","tree"}<=pairs.keys():
        pairs["blend"]=np.mean([pairs[k] for k in ("stride","ridge","tree")],axis=0)
    return pairs

def carry(v,x,ratio):
    if ratio is None:
        return v.copy()
    alpha=np.clip((1.05-x[:,0])/.45,0.,1.)*np.clip((x[:,21]-.065)/.095,0,1)
    return v+alpha*(x[:,21].clip(0,.36)*ratio-v)

def predict(fitted,x):
    models,ratio,_=fitted
    for kind,(v0,v1) in speeds(models,x).items():
        yield kind+"/instant",integrate(x,v0,v0)
        yield kind+"/delayed",integrate(x,v0,v1)
        yield kind+"/carry",integrate(x,v0,carry(v1,x["late"],ratio))
