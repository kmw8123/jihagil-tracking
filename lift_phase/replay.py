"""Reconstruct the frozen forests. Feed each score once, on the measured clock."""
from collections import defaultdict
import numpy as np
from threadpoolctl import threadpool_limits
from lift_inertial import signals,review,run
from .study import (HERE,require,read,version,windows,features,SCALES,sample,fit,
                    score,blend,decide,evaluate)
from .stream import PhaseGate

def compare(tables,old,dy,truth,people,seq,choice):
    paired=dict(both=0,previousOnly=0,currentOnly=0,neither=0)
    groups=defaultdict(lambda:np.zeros(3,int))
    for i in np.flatnonzero(np.isfinite(dy)):
        def hit(prev):
            r=evaluate([tables[i]],dy[[i]],truth[[i]],people[[i]],[seq[i]],choice,previous=prev)
            return r['totals']['hit']
        a,b=hit(old[[i]]),hit(None)
        paired[('neither','currentOnly','previousOnly','both')[2*a+b]]+=1
        groups[people[i]]+=[1,a,b]
    n,a,b=np.array(list(groups.values())).T
    return dict(paired=paired,people=len(n),improved=int(sum(b>a)),unchanged=int(sum(b==a)),
                regressed=int(sum(b<a)),previousMacro=round(float(np.mean(a/n)),6),
                currentMacro=round(float(np.mean(b/n)),6))

def main():
    seal=review.read(HERE/'train.json')
    doc=review.read(HERE/'development.json')
    require(seal['version']==version() and doc['train']==review.stamp(HERE/'train.json'),'Freeze')
    choice=seal['choice']
    tr,_,height,target,subjects,_=read('train')
    train,key=windows('train')
    require(key==seal['input'],'Input digest')
    tables,old,dy,truth,people,_=read('validation')
    require(not set(people)&set(subjects),'Participants overlap')
    raw,vkey=signals.cache('validation')
    require(vkey==doc['input'],'Development digest')
    checked=observed=0
    probs=[]
    for s,pin in zip(SCALES,seal['models'],strict=True):
        model,meta=fit(*sample(train[s],tr,height,target,subjects,np.arange(len(tr))))
        require(meta==pin,'Model signature')
        inputs=[]
        for rows in raw:
            full=features(rows,s)
            inputs.append(full)
            if len(full):
                # An internal decision or final delivery, without any later bins.
                for j in sorted(set((len(full)//2,len(full)-1))):
                    stop=(j+1)*2
                    online=features(rows[max(0,stop-s*4):stop],s)[-1]
                    np.testing.assert_array_equal(online,full[j])
                    checked+=1
                    observed+=int(np.isfinite(online).all())
        probs.append(score(model,inputs))
    seq=[blend(a,b) for a,b in zip(*probs,strict=True)]
    frames=events=0
    for table,p in zip(tables,seq,strict=True):
        gate=PhaseGate(choice)
        prediction=None
        for k,(t,row) in enumerate(zip(table[:,0],p,strict=True)):
            sign=gate.step(float(t),row)
            frames+=1
            if sign:
                require(prediction is None,'Repeated alarm')
                events+=1
                prediction=(k,sign)
        require(decide(table[:,0],p,choice)==prediction,'Online mismatch')
    require(evaluate(tables,dy,truth,people,seq,choice)==doc['current'],'Score replay')
    paired=compare(tables,old,dy,truth,people,seq,choice)
    out=dict(stream=review.stamp(HERE/'stream.py'),script=review.stamp(HERE/'replay.py'),
             development=review.stamp(HERE/'development.json'),records=len(seq),ticks=frames,
             alerts=events,mismatches=0,featureChecks=checked,finiteChecks=observed,
             reusedDevelopment=True,fieldVerified=False,comparison=paired)
    run.save(HERE/'replay.json',out)
    print(out)

if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
