"""Event-level accounting. No label is read by the streaming detector."""
import numpy as np
from lift_inertial.signals import require
from lift_phase.stream import PhaseGate
from .dataset import POSITIONS

def fire(t,seq,choice):
    gate=PhaseGate(choice)
    next_time=-np.inf
    out=[]
    for k,(at,v) in enumerate(zip(t,seq,strict=True)):
        if at<next_time:continue
        sign=gate.step(float(at),v)
        if sign:
            out.append((float(at),sign))
            gate=PhaseGate(choice)
            next_time=at+5.
    return out

def match(events,alarms):
    categories=[]
    lags=[]
    used=set()
    for k,(a,b,d) in enumerate(events):
        limit=events[k+1][0] if k+1<len(events) else np.inf
        eligible=[j for j,(at,s) in enumerate(alarms) if a<=at<limit and at<=b+3.]
        if eligible:
            j=eligible[0]
            used.add(j)
            at,s=alarms[j]
        if not np.isfinite(b):
            key='truncated'
        elif not eligible:
            key='held'
        elif d!=s:
            key='opposite'
        elif at<b:
            key='early'
        else:
            key='hit'
            lags.append(at-b)
        categories.append(key)
    return categories,lags,len(alarms)-len(used)

def summary(examples,alarms):
    by_position={}
    good=np.ones(sum(len(e) for e in examples),dtype=bool)
    hours=sum(t for t in alarms['duration'])/3600
    for name in POSITIONS:
        categories=[]
        lags=[]
        extra=0
        for events,fires in zip(examples,alarms[name],strict=True):
            cats,delta,over=match(events,fires)
            categories+=cats
            lags+=delta
            extra+=over
        good&=np.asarray(categories,dtype='U10')=='hit'
        counts={k:categories.count(k) for k in ('hit','early','opposite','held','truncated')}
        require(sum(counts.values())==len(good),'Event loss')
        by_position[name]=dict(counts=counts,unmatched=extra,perHour=round(extra/hours,3),
                medianLagSec=round(float(np.median(lags)),4) if lags else None)
    return dict(rides=len(good),up=sum(e[2]==1 for events in examples for e in events),
                allFour=int(good.sum()),perPosition=by_position)

def original():
    from lift_phase import study as old
    from lift_inertial import review
    config=review.read(old.HERE/'train.json')
    require(config['version']==old.version(),'Historical configuration')
    tables,_,dy,truth,users,_=old.read('train')
    x,key=old.windows('train')
    require(key==config['input'],'Prior records')
    models=[]
    for s,meta in zip(old.SCALES,config['models'],strict=True):
        clf,now=old.fit(*old.sample(x[s],tables,dy,truth,users,np.arange(len(tables))))
        require(meta==now,'Changed weights')
        models.append(clf)
    return config['choice'],models

def transfer(dataset):
    from .dataset import events
    from lift_inertial.signals import bins
    from lift_phase.learner import features,SCALES,score,blend
    choice,models=original()
    examples=[]
    alarms={'duration':[]}
    input_bins=[]
    for _,seq,y in dataset:
        t=np.arange(len(seq))/80
        examples.append(events(t,y))
        alarms['duration'].append(float(t[-1]))
        for x in seq.transpose((1,0,2)):
            # The quantity passed to bins is the Euclidean norm only.
            input_bins.append(bins(np.c_[t,x[:,0],np.zeros((len(t),2))]))
    p=[score(model,[features(v,s) for v in input_bins]) for s,model in zip(SCALES,models,strict=True)]
    for place in POSITIONS:alarms[place]=[]
    for k,(a,b) in enumerate(zip(*p,strict=True)):
        at=np.arange(1,len(a)+1)*.5
        require(not len(at) or at[-1]<=alarms['duration'][k//4],'After last sample')
        alarms[POSITIONS[k%4]].append(fire(at,blend(a,b),choice))
    return summary(examples,alarms)
