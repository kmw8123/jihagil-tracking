"""Signed one-floor corrections. No timestamps, marker positions or absolute level features."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS',
             'BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'
from pathlib import Path
from hashlib import sha256
from collections import Counter
import json
import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier
from threadpoolctl import threadpool_limits
from tracking.motion import median_pressure
from unseen_site import model,source as src
from ..velocity.learn import setup

HERE=Path(__file__).resolve().parent
check=src.check
read=lambda f:json.loads(f.read_text('utf8'))
sha=lambda f:sha256(f.read_bytes()).hexdigest()
GATES={'strict':.50,'sensitive':.25}


def trajectory(p,H):
    """Relative level and pressure reference AFTER the legacy update, independent of origin."""
    out=np.zeros((len(p),2))
    out[:,1]=np.nan
    ref=None
    count=direction=lev=0
    for i,pt in enumerate(p):
        if np.isfinite(pt):
            check(pt>0,'Invalid pressure')
            if ref is None:ref=pt
            dz=-8434.5*np.log(pt/ref)
            side=int(np.sign(dz)) if abs(dz)>.65*H else 0
            count=count+1 if side and side==direction else int(side!=0)
            direction=side
            if count>=2:
                lev+=direction
                ref*=np.exp(-direction*H/8434.5)
                count=0
            elif abs(dz)<.25*H:ref+=.015*(pt-ref)
            out[i,1]=ref
        else:count=0
        out[i,0]=lev
    np.testing.assert_array_equal(out[1:,0],model.floors(p,0,H))
    return out[1:].T


def raw_at(ts,r):
    if not len(r):return np.full(len(ts),np.nan),np.zeros(len(ts),bool)
    check(np.all(np.diff(r[:,0])>=0),'Unsorted pressure')
    ids=r[:,0].searchsorted(ts,side='right')-1
    ok=(ids>=0)&(ts-r[ids,0]<.5)&(r[ids,1]>0)&np.isfinite(r[ids,1])
    return np.where(ok,r[ids,1],np.nan),ok


def lead_features(w,r,H):
    """All reductions are over trailing windows, never segment ends."""
    t,ps=w['t'],w['p']
    p=ps[1:]
    check(len(ps)==len(t)+1 and len(t)>0,'Bad clock')
    np.testing.assert_array_equal(median_pressure(r,np.r_[t[0]-.5,t]),ps)
    raw,ok=raw_at(t,r)
    level,ref=trajectory(ps,H)
    valid=ok&w['valid']&np.isfinite(p)
    signed=[-8434.5*np.log(p/ref)/H,-8434.5*np.log(raw/ref)/H,-8434.5*np.log(raw/p)/H]
    neutral=[]
    # ACCE magnitudes, vertical and transverse variation from the training encoder.
    imu=np.c_[w['x'][:,3:6],np.abs(w['turn'])]
    for n in (2,4,8,16):
        j=np.arange(len(t))[:,None]-np.arange(n,-1,-1)
        ids=np.maximum(j,0)
        pv=p[ids]
        mask=(j>=0)&np.isfinite(pv)
        heights=np.where(mask,-8434.5*np.log(pv/p[:,None])/H,0.)
        valid_pair=mask[:,1:]&mask[:,:-1]
        change=np.where(valid_pair,np.diff(heights,axis=1),0.)
        signed.extend([-heights[:,0],-(heights.sum(1)/np.maximum(1,mask.sum(1))),
                        np.sign(change).mean(1),level-level[ids[:,0]]])
        neutral.extend([np.abs(change).sum(1),np.std(change,axis=1)])
        if n in (4,16):
            iv=imu[ids[:,1:]]
            neutral.extend(iv.mean(1).T)
            neutral.extend(iv.std(1).T)
    a=np.nan_to_num(np.column_stack(signed),nan=0.,posinf=0.,neginf=0.)
    b=np.column_stack(neutral)
    features=np.stack((np.c_[-a,b],np.c_[a,b]),axis=1).astype('f')
    check(np.isfinite(features).all(),'Invalid feature')
    return features,valid,level


def inputs(site,f):
    w=src.view(site,f)
    with np.load(f,allow_pickle=False) as z:r=z['PRES']
    return w,r


def fingerprint(tree):
    h=sha256()
    for a in tree.estimators_:
        for k in ('feature','threshold','children_left','children_right','value'):
            h.update(getattr(a.tree_,k).tobytes())
    return h.hexdigest()


def fit(H):
    x=[];targets=[];train={k:Counter() for k in src.TRAIN}
    for site,f in src.files(src.TRAIN):
        c=train[site]; c['walks']+=1
        w,r=inputs(site,f)
        if not len(r):continue
        features,valid,level=lead_features(w,r,H)
        # The only rows exposed to the learner are labelled training instants.
        marks=src.label(f)[1:]
        idx=w['t'].searchsorted(marks[:,0],side='right')-1
        eligible=(idx>=0)&(marks[:,0]-w['t'][idx]<=.501)&valid[idx]
        j=idx[eligible]
        if not len(j):continue
        residual=marks[eligible,3]-w['start'][3]-level[j]
        check((abs(residual)<=1).all(),'Unmodeled training target')
        c.update(used_walks=1,marks=len(j),up=int(sum(residual==1)),down=int(sum(residual==-1)))
        x.append(features[j].reshape(2*len(j),-1))
        targets.append((residual[:,None]==[-1,1]).reshape(-1))
    x=np.vstack(x);y=np.concatenate(targets)
    tree=ExtraTreesClassifier(n_estimators=192,max_depth=9,min_samples_leaf=6,
          max_features=.7,random_state=43931,n_jobs=1)
    tree.fit(x,y,sample_weight=np.where(y,5.,1.))
    d=dict(training=train,rows=len(y),positive=int(y.sum()),features=x.shape[1],
           model_hash=fingerprint(tree),sklearn=sklearn.__version__,height_m=H)
    return tree,d


def filter_scores(level,probs,valid,threshold):
    """Display only. Never overwrite the underlying barometric reference."""
    out=np.zeros(len(level),int)
    prev=active=pending=0
    for i,(lev,(down,up),ok) in enumerate(zip(level,probs,valid,strict=True)):
        if not ok or lev!=prev:active=pending=0
        prev=lev
        if not ok:continue
        sign=int(up>down)-int(down>up)
        score=max(up,down)
        keep=active and sign==active and score>=threshold*.5
        request=sign if score>=threshold else 0
        active=active if keep else (request if pending==request else 0)
        pending=request
        out[i]=active
    return out


def infer(w,r,H,tree):
    x,valid,level=lead_features(w,r,H)
    probs=np.zeros((len(x),2))
    if valid.any():
        prob=tree.predict_proba(x[valid].reshape(-1,x.shape[-1]))[:,1]
        probs[valid]=prob.reshape(-1,2)
    return {k:filter_scores(level,probs,valid,a) for k,a in GATES.items()}


def outputs(w,r,tree,config,arms):
    raw=model.predict(w,*config)
    H=float(config[0]['height'])
    use=('t','p','x','turn','valid')
    sensor={k:w[k] for k in use}
    offsets=infer(sensor,r,H,tree)
    n=len(w['t'])//2
    before={k:arg[:n+int(k=='p')] for k,arg in sensor.items()}
    cut=infer(before,r[r[:,0]<=w['t'][n-1]],H,tree)
    rows={'base':raw}
    for key in arms:
        np.testing.assert_array_equal(cut[key],offsets[key][:n])
        rows[key]=raw.copy()
        rows[key][:,2]+=offsets[key]
        if not len(r):np.testing.assert_array_equal(rows[key],raw)
    return rows
