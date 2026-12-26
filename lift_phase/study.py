"""Subject-disjoint training selection. Development calls load a frozen forest pair."""
import json,sys
from hashlib import sha256
import numpy as np
from threadpoolctl import threadpool_limits
import sklearn
from lift_inertial import signals,review,run
from .samples import HERE,prep,read,checksum,milestones,require
from .learner import SCALES,CHOICES,features,sample,fit,score,blend,decide

def version():
    return dict(plan=checksum(),learner=review.stamp(HERE/'learner.py'),study=review.stamp(HERE/'study.py'),
                numpy=np.__version__,sklearn=sklearn.__version__)

def outcome(dy,t,h,d,arrive):
    if not d:
        return 'held'
    if not np.isfinite(h) or not np.isfinite(arrive):
        return 'unverifiable'
    if dy*d<0:
        return 'opposite'
    if t<arrive:
        return 'early'
    return 'hit' if abs(h-dy)<=.9 else 'outside'

def evaluate(tables,dy,truth,people,predictions,choice,delay=0,previous=None):
    totals={key:0 for key in ['hit','opposite','early','outside','held','unverifiable']}
    unlabelled={key:0 for key in ['same','opposite','held']}
    nonrides=alarms=reference=missingArrival=belowHalf=measured=0
    latencies=[]
    for ix,arr in enumerate(tables):
        t,h=arr.T
        if previous is not None:
            if not np.isfinite(dy[ix]):continue
            at,d,value=previous[ix]
            if not np.isfinite(d):d=0
        else:
            event=decide(t,predictions[ix],choice)
            at=d=0
            value=np.nan
            if event is not None:
                i,d=event
                at=t[i]+delay
                if delay:
                    j=np.searchsorted(t,at,side='right')-1
                    if at>t[-1] or at-t[j]>.55:
                        d=0
                    else:value=h[j]
                else:value=h[i]
        if not truth[ix]:
            nonrides+=1
            alarms+=int(bool(d))
            continue
        if not np.isfinite(dy[ix]):
            unlabelled['held' if not d else 'same' if d==truth[ix] else 'opposite']+=1
            continue
        reference+=1
        start,arrive=milestones(t,h,dy[ix])
        missingArrival+=int(not np.isfinite(arrive))
        key=outcome(dy[ix],at,value,d,arrive)
        totals[key]+=1
        if d and np.isfinite(value):
            measured+=1
            belowHalf+=int(value/dy[ix]<.5)
        if key=='hit':latencies.append(at-arrive)
    require(sum(totals.values())==reference==int(np.isfinite(dy).sum()),'Missing references')
    errors=reference-totals['hit']-totals['held']
    return dict(reference=reference,referencePeople=len(set(people[np.isfinite(dy)])),
                missingArrival=missingArrival,totals=totals,wrongArrival=errors,
                nonLifts=nonrides,otherAlarms=alarms,withoutReference=unlabelled,
                belowHalf=belowHalf,measured=measured,
                medianLag=round(float(np.median(latencies)),3) if latencies else None,
                objective=totals['hit']-2*(errors+alarms))

def windows(part):
    raw,key=signals.cache(part)
    return {s:[features(x,s) for x in raw] for s in SCALES},key

def calibration():
    tables,_,dy,truth,people,fold=read('train')
    xs,key=windows('train')
    require(len(set(people))==63 and len(tables)==1489,'Training only')
    predictions=[None]*len(truth)
    reports=[]
    for k in range(3):
        train,dev=np.flatnonzero(fold!=k),np.flatnonzero(fold==k)
        require(not (set(people[train])&set(people[dev])),'Leak')
        two=[]
        report={'participants':len(set(people[dev])),'records':len(dev),'models':[]}
        for scale in SCALES:
            classifier,meta=fit(*sample(xs[scale],tables,dy,truth,people,train))
            report['models'].append(meta)
            two.append(score(classifier,[xs[scale][i] for i in dev]))
        for i,a,b in zip(dev,*two,strict=True):
            require(predictions[i] is None,'Duplicate')
            predictions[i]=blend(a,b)
        reports.append(report)
        print('Fold finished',k+1,flush=True)
    trials=[]
    for choice in CHOICES:
        r=evaluate(tables,dy,truth,people,predictions,choice)
        trials.append(dict(choice=list(choice),results=r))
    select=max(trials,key=lambda u:(u['results']['objective'],-u['results']['otherAlarms'],u['choice']))
    final=[]
    for scale in SCALES:
        _,meta=fit(*sample(xs[scale],tables,dy,truth,people,np.arange(len(truth))))
        final.append(meta)
    out=dict(version=version(),input=key,trainingOnly=True,fieldVerified=False,
             folds=reports,candidates=trials,choice=select['choice'],models=final)
    run.save(HERE/'train.json',out)
    print('Frozen',select)

def development():
    seal=review.read(HERE/'train.json')
    require(seal['version']==version(),'Stale model')
    choice=seal['choice']
    tr,_,height,target,subjects,_=read('train')
    train,key=windows('train')
    require(key==seal['input'],'Training cache')
    models=[]
    for scale,pinned in zip(SCALES,seal['models'],strict=True):
        clf,meta=fit(*sample(train[scale],tr,height,target,subjects,np.arange(len(tr))))
        require(pinned==meta,'Different classifier')
        models.append(clf)
    tables,old,dy,truth,people,_=read('validation')
    require(len(set(people))==21 and not set(people)&set(subjects) and len(tables)==943,'Development only')
    x,inputkey=windows('validation')
    p=[score(c,x[s]) for c,s in zip(models,SCALES,strict=True)]
    predictions=[blend(a,b) for a,b in zip(*p,strict=True)]
    base=evaluate(tables,dy,truth,people,[],choice,previous=old)
    require(base['measured']==37 and base['belowHalf']==33,'Different first alarm state')
    base['nonLifts']=base['otherAlarms']=base['withoutReference']=None
    now=evaluate(tables,dy,truth,people,predictions,choice)
    lag=evaluate(tables,dy,truth,people,predictions,choice,delay=2.)
    checks=0
    for t,v in zip(tables,predictions,strict=True):
        for idx in [len(v)//3,len(v)//2,len(v)*2//3]:
            event=decide(t[:,0],v,choice)
            prefix=decide(t[:idx,0],v[:idx],choice)
            require((event if event and event[0]<idx else None)==prefix,'Future dependency')
            checks+=1
    alarm_limit=review.read(HERE.parent/'lift_distance/development.json')['metrics']['otherAlarms']
    keep=now['totals']['hit']>base['totals']['hit'] and now['wrongArrival']<=base['wrongArrival'] and now['otherAlarms']<=alarm_limit
    out=dict(train=review.stamp(HERE/'train.json'),input=inputkey,output=sha256(np.vstack(predictions).astype('<f8').tobytes()).hexdigest(),
             reusedDevelopment=True,stationTracks=0,fieldVerified=False,checks=checks,
             old=base,current=now,simulatedTwoSecondDelay=lag,oldNonLiftLimit=alarm_limit,advance=keep)
    run.save(HERE/'development.json',out)
    print(json.dumps({k:out[k] for k in ['old','current','simulatedTwoSecondDelay','advance']}))

if __name__=='__main__':
    with threadpool_limits(limits=1):
        {'train':calibration,'development':development}[sys.argv[1]]()
