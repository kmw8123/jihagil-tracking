"""Replay previously used development participants after freezing the training choice."""
from hashlib import sha256
import json
import numpy as np
from lift_inertial import signals,model,run,review
from lift_inertial.signals import prior,require
from lift_causal import clock,run as current
from lift_causal.fusion import SCENARIOS
from . import wave,train
from .wave import HERE


def rows(clf,config):
    x,digest=signals.cache('validation')
    p,t,clocks=clock.clocks()
    require(digest==clock.HISTORY['seal']['validation'] and clocks==review.read(current.FROZEN)['clock'],'Development inputs')
    out={k:[] for k in SCENARIOS}
    checks=0
    for low in range(0,len(x),32):
        proposals=[wave.features(a) for a in x[low:low+32]]
        for i,(z,probs) in enumerate(zip(proposals,model.predict(clf,proposals),strict=True),low):
            require(len(t[i])==len(x[i]),'Clock width')
            ev=wave.events(z,probs,t[i])
            end=float(p[i][-1,0])
            cut=end/2
            n=np.searchsorted(t[i],cut,side='right')
            half=wave.features(x[i][:n])
            ok=z.index<n
            require(np.array_equal(z.index[ok],half.index) and np.array_equal(z.sign[ok],half.sign)
                    and np.allclose(z.features[ok],half.features,rtol=0,atol=1e-10),'Feature prefix')
            for scene in SCENARIOS:
                seq=wave.replay(ev,end,config,p[i],scene)
                early=wave.replay([v for v in ev if v[0]<=cut],cut,config,p[i][p[i][:,0]<=cut],scene)
                require(early==[v for v in seq if v[0]<=cut],'Event prefix')
                checks+=1
                out[scene].append(seq)
    return out,dict(clock=clocks,input=digest,checks=checks,
                    signature=sha256(json.dumps(out,sort_keys=True).encode()).hexdigest())


def assess():
    choice=review.read(HERE/'selection.json')
    x,h,y,who=train.load()
    require(choice['source']==train.pins() and choice['input']==h,'Training lock')
    cfg=choice['selection']
    clf,meta=wave.fit((wave.features(row) for row in x),y)
    require(meta==choice['model'],'Model lock')
    results,seal=rows(clf,(cfg['threshold'],cfg['streak']))
    seal.update(model=meta,training=review.stamp(HERE/'selection.json'),implementation=review.stamp(HERE/'eval.py'))
    run.save(HERE/'freeze.json',seal)
    old=review.read(current.REPORT)
    _,labels,dev,_=prior.rows('validation',prior.assignment())
    truth=run.directions(labels)
    require(len(dev)==943 and len(set(dev))==21 and not set(who)&set(dev),'Participant split')
    report=dict(seal=seal,records=len(dev),participants=len(set(dev)),riders=len(set(dev[truth!=0])),
                split='reused-development',independent=False,stationAccuracy=False,comparison={})
    keep=True
    for k,v in results.items():
        base=old['results'][k]['all']['policies']['wait']['totals']
        m=wave.score(v,truth)
        require(m['correct']+m['opposite']+m['omitted']==125 and m['false_alarm']+m['quiet']==818,'Denominators')
        report['comparison'][k]=dict(previous=base,candidate=m)
        print(k,m)
        keep &= m['correct']>base['correct_direction_only'] and m['opposite']<=base['opposite_at_least_once'] and m['false_alarm']<=base['false_alarm']
    report['replace']=bool(keep)
    run.save(HERE/'report.json',report)

if __name__=='__main__':assess()
