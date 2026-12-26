"""Causal one-device features and continuous stair alerts at each half second."""
import numpy as np
from hashlib import sha256
from sklearn.ensemble import ExtraTreesClassifier
from .dataset import require

def features(raw):
    """Raw has acceleration norm and angular rate norm in that order."""
    require(raw.ndim==2 and raw.shape[1]==2 and np.isfinite(raw).all(),'IMU')
    n=len(raw)//40
    ticks=np.arange(160,n*40+1,40)-1
    if not len(ticks):
        return ticks,np.empty((0,82),np.float32)
    a,g=np.lib.stride_tricks.sliding_window_view(raw,160,axis=0)[::40].transpose((1,0,2))
    def stat(x):
        y=x.reshape(len(x),4,40)
        z=x-x.mean(1,keepdims=True)
        dx=np.diff(x,axis=1)
        parts=[y.mean(2),y.std(2),y.max(2),y.min(2)]
        centered=z.reshape(len(z),4,40)
        scale=x.std(1)**2+1.e-7
        extra=[x.mean(1),x.std(1),abs(dx).mean(1),dx.std(1),abs(dx).max(1),
               (z>0).mean(1),np.mean(z[:,1:]*z[:,:-1]<0,axis=1),
               np.mean(z**3,1)/scale**1.5,np.mean(z**4,1)/scale**2,
               abs(centered.mean(2)).max(1)]
        for lag in (4,8,12,16,20,24,28,32,36,40,44,48):
            extra.append(np.mean(z[:,lag:]*z[:,:-lag],1)/scale)
        return np.column_stack([*parts,*extra])
    def corr(x,y):
        return np.mean((x-x.mean(1,keepdims=True))*(y-y.mean(1,keepdims=True)),1)/(x.std(1)*y.std(1)+1e-7)
    mix=[corr(a,g),corr(np.abs(a-a.mean(1,keepdims=True)),g)]
    for k in (10,20):mix.extend([corr(a[:,k:],g[:,:-k]),corr(g[:,k:],a[:,:-k])])
    values=np.column_stack([stat(a),stat(g),*mix]).astype('f4')
    require(values.shape==(len(ticks),82) and np.isfinite(values).all(),'Shape')
    return ticks,values

def alerts(probs,ticks):
    require(len(probs)==len(ticks) and np.all(np.diff(ticks)==40),'Cadence')
    if not len(ticks):return []
    d=np.where(probs[:,1]>=.55,1,np.where(probs[:,2]>=.55,-1,0))
    end=np.r_[False,(d[1:]!=0)&(d[1:]==d[:-1])]
    issue=np.flatnonzero(end&~np.r_[False,end[:-1]])
    # Two adjacent, different signs can never each be the second of a run.
    return [(int(ticks[j]),int(d[j])) for j in issue]

def fit(data,width):
    x,y,w=data
    clf=ExtraTreesClassifier(n_estimators=128,max_depth=16,min_samples_leaf=3,
        random_state=261226,max_features=.4,n_jobs=2)
    clf.fit(x[:,:width],y,sample_weight=w)
    digest=sha256()
    for tree in clf.estimators_:
        for key in ('children_left','children_right','feature','threshold','value'):
            digest.update(getattr(tree.tree_,key).tobytes())
    return clf,dict(width=width,examples=np.bincount(y).tolist(),weights=digest.hexdigest())

def arrays(rows):
    xs=[];ys=[];gs=[]
    for person,x,y in rows:
        for unit in range(4):
            ticks,v=features(x[:,unit])
            labels=np.where(y[ticks]==2,1,np.where(y[ticks]==3,2,0))
            take=(labels!=0)|(np.arange(len(labels))%6==0)
            xs.append(v[take])
            ys.append(labels[take])
            gs.append(np.repeat(person,int(take.sum())))
    x,y,g=np.vstack(xs),np.concatenate(ys),np.concatenate(gs)
    w=np.zeros(len(y))
    for c in range(3):
        ok=y==c
        people,inv,size=np.unique(g[ok],return_inverse=True,return_counts=True)
        require(len(people)>1,'No transfer for this class')
        w[ok]=1/size[inv]/len(people)
    np.testing.assert_allclose(np.bincount(y,weights=w),np.ones(3))
    return x,y,w*len(y)/3

def segments(y):
    cuts=np.r_[0,np.flatnonzero(np.diff(y)!=0)+1,len(y)]
    return [(int(i),int(j),1 if y[i]==2 else -1) for i,j in zip(cuts,cuts[1:]) if y[i] in (2,3)]

def tally(y,fires):
    others=np.zeros(7,int)
    matched=set()
    results=[];delays=[]
    for start,stop,d in segments(y):
        ids=[i for i,(t,s) in enumerate(fires) if start<=t<stop]
        if not ids:
            status='held'
        else:
            k=ids[0]
            matched.add(k)
            t,s=fires[k]
            status='hit' if d==s else 'opposite'
            if status=='hit':delays.append((t-start)/80.)
        results.append((status,d))
    for k,(t,s) in enumerate(fires):
        if k not in matched:
            others[6 if y[t] in (2,3) else y[t]]+=1
    return results,delays,others
