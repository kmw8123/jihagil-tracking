"""SIMUL training and participant-disjoint validation. Only aggregates leave local storage."""
import sys
import numpy as np
import sklearn
from threadpoolctl import threadpool_limits
from . import dataset,stairs,elevator
from .dataset import HERE,POSITIONS,run,review,require,load
from lift_phase import study as phase

def version():
    files=('PLAN.md','STAIRS_PLAN.md','stairs.py','dataset.py','study.py','elevator.py')
    return dict(source=dataset.DIGEST,project=dataset.SHA,
            code={f:review.stamp(HERE/f) for f in files},numpy=np.__version__,sklearn=sklearn.__version__,
            phase=review.stamp(phase.HERE/'train.json'),
            gate=review.stamp(phase.HERE/'stream.py'),accel=review.stamp(phase.HERE.parent/'lift_inertial/signals.py'))

def overview(data):
    people=set(w for w,_,y in data)
    lifts=set();stairs_people=set()
    spans=[];rides=[]
    for w,x,y in data:
        parts=stairs.segments(y)
        e=dataset.events(np.arange(len(y))/80,y)
        if parts:stairs_people.add(w)
        if e:lifts.add(w)
        spans.extend(parts)
        rides.extend(e)
    return dict(records=len(data),participants=len(people),totalSec=round(sum((len(y)-1)/80 for _,x,y in data),3),
                stairUsers=len(stairs_people),liftUsers=len(lifts),stairSegments=len(spans),stairUp=sum(d==1 for _,_,d in spans),
                liftRides=len(rides),liftUp=sum(d==1 for _,_,d in rides),
                shortStairs=sum(b-a<160 for a,b,d in spans))

def forests():
    rows,key=load('train')
    arrays=stairs.arrays(rows)
    models=[];meta=[]
    for width in (38,82):
        clf,info=stairs.fit(arrays,width)
        models.append(clf);meta.append(info)
        print('Trained',width,info['examples'],flush=True)
    cfg=dict(version=version(),training=overview(rows),data=key,models=meta,trainOnly=True)
    return cfg,models,{w for w,_,y in rows}

def evaluate(models,data):
    # No class labels supplied to the feature generator, model, or alert logic.
    raw={m:{p:[] for p in POSITIONS} for m in ('acceleration','fused')}
    checks=0
    for _,x,y in data:
        for j,name in enumerate(POSITIONS):
            ticks,f=stairs.features(x[:,j])
            for k in (0,len(ticks)//2,len(ticks)-1):
                last=ticks[k]
                _,one=stairs.features(x[last-159:last+1,j])
                np.testing.assert_allclose(one[0],f[k],atol=1e-6,rtol=1e-5)
                checks+=1
            for kind,clf in zip(raw,models,strict=True):
                p=clf.predict_proba(f[:,:clf.n_features_in_]).round(10)
                obs=stairs.alerts(p,ticks)
                mid=len(p)//2
                require(stairs.alerts(p[:mid],ticks[:mid])==[r for r in obs if r[0]<ticks[mid]],'Future')
                raw[kind][name].append(stairs.tally(y,obs))
    print('Sequential samples checked',checks,flush=True)
    hrs=sum((len(y)-1)/80 for _,x,y in data)/3600
    report={}
    vectors={}
    for kind in raw:
        results={}
        correct=[]
        for name,batches in raw[kind].items():
            values=[r for batch,_,_ in batches for r in batch]
            hits=np.asarray([v=='hit' for v,d in values],bool)
            correct.append(hits)
            lat=[r for _,delay,_ in batches for r in delay]
            more=np.sum([s for _,_,s in batches],axis=0)
            others=dict(zip(('standing','walk','upLift','downLift','repeats'),more[[0,1,4,5,6]].tolist(),strict=True))
            counts={k:sum(v==k for v,d in values) for k in ('hit','held','opposite')}
            require(sum(counts.values())==len(values),'Lost motion')
            results[name]=dict(counts=counts,correctUp=sum(v=='hit' and d==1 for v,d in values),
                correctDown=sum(v=='hit' and d==-1 for v,d in values),unmatched=int(more.sum()),
                extras=others,perHour=round(float(more.sum())/hrs,3),
                medianLagSec=round(float(np.median(lat)),3) if lat else None)
        mat=np.array(correct)
        vectors[kind]=mat.all(0)
        report[kind]=dict(allFour=int(mat.all(0).sum()),individual=int(mat.sum()),
            unmatched=sum(r['unmatched'] for r in results.values()),perPosition=results)
    b,c=vectors.values()
    old,new=report.values()
    pair=dict(both=int(sum(b&c)),baseOnly=int(sum(b&~c)),newOnly=int(sum(~b&c)),neither=int(sum(~b&~c)))
    return dict(stairs=report,pairedStairs=pair,windowChecks=checks,
                considerForFollowup=new['allFour']>old['allFour'] and new['unmatched']<=old['unmatched'])

def main(mode):
    require(mode in ('train','validation'),'Training or validation only')
    if mode=='train':
        cfg,models,who=forests()
        run.save(HERE/'freeze.json',cfg)
        print(cfg['training'])
        return
    lock=review.read(HERE/'freeze.json')
    require(lock['version']==version(),'Unfrozen')
    cfg,models,train=forests()
    require(cfg==lock,'Weights')
    data,key=load('validation')
    require(not train&{w for w,_,_ in data},'Split')
    all_info=overview(data)
    print(all_info,flush=True)
    outcome=evaluate(models,data)
    result=dict(study=review.stamp(HERE/'freeze.json'),data=key,validation=all_info,
             elevator=elevator.transfer(data),**outcome,fieldVerified=False,stationTracks=0,
             phoneTested=False,sealedUsersRead=0)
    run.save(HERE/'validation.json',result)
    print('Finished',result['pairedStairs'],result['considerForFollowup'])

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
