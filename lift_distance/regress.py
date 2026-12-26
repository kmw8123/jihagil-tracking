"""Fit and freeze before opening the reused development partition."""
from hashlib import sha256
import sys
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits
from lift_inertial import run,review
from .segments import load,require,stamp,HERE

def digest(model):
    h=sha256()
    for t in model.estimators_:
        for col in ['children_left','children_right','feature','threshold','value']:
            h.update(getattr(t.tree_,col).tobytes())
    return h.hexdigest()

def fit(data,people,eligible):
    keep=eligible & np.isfinite(data['y']) & np.isfinite(data['x']).all(axis=1)
    ids=people[keep]
    require(len(set(ids))>=2,'Insufficient participants for regression')
    model=ExtraTreesRegressor(n_estimators=192,max_depth=8,min_samples_leaf=3,
                               max_features=.75,random_state=261226,n_jobs=1)
    w=np.array([1./np.sum(ids==p) for p in ids])
    model.fit(data['x'][keep],np.abs(data['y'][keep]),sample_weight=w/w.mean())
    median=float(np.median(abs(data['y'][eligible & np.isfinite(data['y'])])))
    return model,median,dict(records=int(keep.sum()),participants=len(set(ids)),
        trainingMedian=round(median,4),weights=digest(model),dimensions=int(data['x'].shape[1]))

def predict(data,mask,model,median):
    signs=data['sign'][mask]
    x=data['x'][mask]
    ok=np.isfinite(x).all(axis=1)&(signs!=0)
    pred=np.full((len(x),3),np.nan)
    if ok.any():
        pred[ok]=np.column_stack([np.repeat(median,ok.sum()),abs(x[ok,41]),
                                  model.predict(x[ok])])*signs[ok,None]
    return pred

def score(data,labels,people,pred):
    from collections import Counter
    lift=labels!=0
    have=np.isfinite(data['y'])
    sign=data['sign']
    all_values=pred[have]
    y=data['y'][have]
    cohort=people[have]
    require(np.all(lift[have]) and np.all(np.sign(y)==labels[have]),'Reference ordering')
    counts=Counter(data['reason'][lift].tolist())
    results=dict(records=len(labels),participants=len(set(people)),lifts=int(lift.sum()),
                 liftPeople=len(set(people[lift])),reasons=dict(counts),reference=int(have.sum()),
                 referencePeople=len(set(cohort)),
                 correctFirst=int(np.sum(lift&(sign==labels))),
                 wrongFirst=int(np.sum(lift&(sign==-labels))),
                 noFirst=int(np.sum(lift&(sign==0))),
                 otherAlarms=int(np.sum((~lift)&(sign!=0))),
                 missingReferenceEstimates=int(np.sum(lift&~have&np.isfinite(pred[:,2]))),
                 profile={},tests={})
    require(len(y)>0,'No proxy references')
    results['profile']={'p10medianp90':np.quantile(abs(y),[.1,.5,.9]).round(3).tolist(),
                        'distinctRoundedMetres':int(len(set(np.rint(abs(y)))))}
    for name,x in zip(['trainMedian','zeroVelocity','extraTrees'],all_values.T,strict=True):
        valid=np.isfinite(x)
        error=np.abs(x-y)
        same=(x*y)>0
        def hit(r):return (error<=r)&same
        principal=hit(.9)
        results['tests'][name]=dict(
            estimated=int(valid.sum()),held=int((~valid).sum()),
            opposite=int((valid&~same).sum()),at90=int(principal.sum()),
            at150=int(hit(1.5).sum()),at300=int(hit(3.).sum()),
            conditionalMedAE=round(float(np.median(error[valid])),4) if valid.any() else None,
            macro90=round(float(np.mean([principal[cohort==p].mean() for p in set(cohort)])),6))
    return results

def freeze():
    train,truth,who=load('train')
    forest,m,meta=fit(train,who,np.ones(len(who),bool))
    pred=np.empty((len(who),3))
    stages=[]
    for k in range(3):
        dev=train['fold']==k
        require(not set(who[dev])&set(who[~dev]),'Overlap')
        reg,base,info=fit(train,who,~dev)
        pred[dev]=predict(train,dev,reg,base)
        stages.append(info)
    # Detector features for training observations are out of fold, but inner
    # regression folds can share detector training data. Diagnostic only.
    doc=dict(source=review.stamp(HERE/'regress.py'),inputs=stamp(),trained=meta,folds=stages,
             diagnostic=score(train,truth,who,pred),independent=False,fieldVerified=False)
    run.save(HERE/'frozen.json',doc)
    return forest,m,who,doc

def evaluate():
    require((HERE/'frozen.json').is_file(),'Train and freeze first')
    forest,m,who,_=freeze()
    data,truth,participants=load('validation')
    require(not set(who)&set(participants),'Holdout overlap')
    preds=predict(data,np.ones(len(truth),bool),forest,m)
    totals=score(data,truth,participants,preds)
    doc=dict(frozen=review.stamp(HERE/'frozen.json'),reusedDevelopment=True,independent=False,
             reference='pressure proxy',fieldVerified=False,stationTracks=0,
             outputs=sha256(preds.astype('<f8').tobytes()).hexdigest(),metrics=totals)
    run.save(HERE/'development.json',doc)
    return totals

if __name__=='__main__':
    with threadpool_limits(limits=1):
        require(sys.argv[1] in ('train','development'),'Unknown mode')
        print(freeze()[3]['diagnostic'] if sys.argv[1]=='train' else evaluate())
