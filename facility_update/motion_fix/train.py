"""Training only. Building identity, reference tracks and maps are not features."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
import sklearn
from pathlib import Path
from hashlib import sha256
from unseen_site import model,source as src
from tracking.train import xy
from ..velocity.learn import setup

HERE=Path(__file__).parent
HOME=HERE.parent
def sha(path):
    return sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
def pins(files):return {k:sha(HERE/k) for k in files}
def gps(f):
    with np.load(f,allow_pickle=False) as r:return r['GNSS']
def course(raw):
    valid=np.isfinite(raw).all(1)
    ix=np.maximum.accumulate(np.where(valid,np.arange(len(raw))+1,0))
    z=np.r_[0j,raw[:,0]+1j*raw[:,1]][ix]
    return np.diff(z,prepend=0j)
def observed(g,t,start):
    if not len(g):return np.zeros(0,dtype=int),g
    ok=np.isfinite(g).all(1)&(g[:,0]>start[0])&(g[:,0]<=t[-1])&(g[:,3]>0)&(g[:,3]<=50)
    ok&=(abs(g[:,1])<=90)&(abs(g[:,2])<=180)
    g=g[ok]
    if not len(g):return np.zeros(0,dtype=int),g
    src.check(np.all(np.diff(g[:,0])>=0),'GNSS order')
    j=t.searchsorted(g[:,0])
    last=np.r_[j[:-1]!=j[1:],True]
    j,g=j[last],g[last]
    changed=np.r_[True,(g[1:,1:3]!=g[:-1,1:3]).any(1)]
    return j[changed],g[changed]

def encode(g,t,start,raw):
    i,h=observed(g,t,start)
    pos=xy(h,start[1:3])
    z=pos[:,0]+1j*pos[:,1]
    r=h[:,3]
    stamps=h[:,0]
    delta=course(raw)
    path=np.cumsum(abs(delta))[i]
    travel=np.cumsum(delta)[i]
    cols=[r,1./np.maximum(1.,r),np.maximum(abs(z)-path,0),abs(z-travel)/(path+5),
          abs(delta[i]),np.minimum(path,100),np.minimum(60,stamps-start[0])]
    for sec in (4,12,30):
        ids=np.arange(len(i))[:,None]-np.arange(1,2*sec+2)
        j=np.maximum(0,ids)
        dt=stamps[:,None]-stamps[j]
        active=(ids>=0)&(dt<=sec)
        count=active.sum(1)
        def mean(x):return np.where(active,x,0.).sum(1)/np.maximum(1,count)
        moved=z[:,None]-z[j]
        off=moved-(travel[:,None]-travel[j])
        length=path[:,None]-path[j]
        cols.extend([count,mean(dt),mean(r[j]),mean(abs(moved)<.2),
            mean(abs(r[:,None]-r[j])),mean(abs(moved)),mean(abs(moved)/np.maximum(.5,dt)),
            mean(abs(off)),abs(mean(off)),mean(abs(off)/np.maximum(5.,r[j])),
            mean(np.maximum(0,abs(moved)-length)),mean(length)])
    x=np.column_stack(cols).astype('f')
    src.check(np.isfinite(x).all(),'Nonfinite trust features')
    return i,stamps,z,r,x

def match(obs,t,y):
    i,stamps,z,r,_=obs
    j=np.minimum(np.searchsorted(y[:,0],stamps),len(y)-1)
    mask=(j>0)&(y[j,0]-stamps<=1.5)&(t[i]<=y[j,0])
    j=j[mask]
    v=xy(y[j],y[0,1:3])
    err=abs((v[:,0]+1j*v[:,1])-z[mask])
    w=1./np.bincount(j)[j] if len(j) else np.empty(0)
    return mask,err,w

def rate(w,raw,y):
    pos=xy(y,y[0,1:3]);target=pos[:,0]+1j*pos[:,1]
    steps=course(raw)
    length=np.r_[0,np.cumsum(abs(steps))]
    dist=np.r_[0j,np.cumsum(steps)]
    idx=w['t'].searchsorted(y[:,0],side='right')
    delta=np.diff(length[idx])
    tm=np.diff(y[:,0])
    valid=np.diff(np.r_[0,np.cumsum(~np.isfinite(raw).all(1))][idx])==0
    good=valid&(np.diff(y[:,3])==0)&(tm>=2)&(tm<=40)&(delta>=2)
    return abs(np.diff(dist[idx])-np.diff(target))[good]/delta[good]

def train(net):
    samples=[];summary={};weights=[]
    for s,f in src.files(src.TRAIN):
        w=src.view(s,f);y=src.label(f)
        raw=model.predict(w,*net)
        obs=encode(gps(f),w['t'],w['start'],raw)
        mask,err,importance=match(obs,w['t'],y)
        samples.append((s,obs[-1][mask],np.log1p(np.minimum(80,err)),importance,rate(w,raw,y)))
    X=[];Y=[]
    for site in src.TRAIN:
        rows=[r for r in samples if r[0]==site]
        row=lambda j:np.concatenate([r[j] for r in rows],axis=0)
        X.append(row(1));Y.append(row(2));w=row(3);ratio=row(4)
        src.check(len(w)>=20 and len(ratio)>30,'Support')
        weights.append(w/w.sum())
        summary[site]=dict(records=len(rows),gnss_walks=sum(len(r[2])>0 for r in rows),
              matches=len(w),marks=int(round(w.sum())),segments=len(ratio),drift=float(np.median(ratio)))
    x=np.vstack(X);y=np.concatenate(Y);wt=np.concatenate(weights)
    tree=ExtraTreesRegressor(n_estimators=96,max_depth=8,min_samples_leaf=8,n_jobs=1,random_state=419875)
    tree.fit(x,y,sample_weight=wt)
    digest=sha256()
    for a in tree.estimators_:
        for q in ('feature','threshold','children_left','children_right','value'):
            digest.update(getattr(a.tree_,q).tobytes())
    slope=float(np.median([q['drift'] for q in summary.values()]))
    return tree,dict(training=summary,digest=digest.hexdigest(),slope=slope,
                     sklearn=sklearn.__version__,columns=x.shape[1])

if __name__=='__main__':
    tree,doc=train(setup())
    src.save_json(HERE/'fit.json',dict(source=pins(['PLAN.md','train.py','../velocity/learn.py',
        '../../unseen_site/fit.json','../../tracking/train.py']),**doc))
    print(doc)
