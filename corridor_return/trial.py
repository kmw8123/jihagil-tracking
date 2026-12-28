"""Closed-loop development comparison, using the unmodified live beam as shadow."""
from collections import Counter
import numpy as np
from graph_walker import pace
from corridor_alarm.features import describe,expanded
from corridor_alarm.live import gate
from horizon_policy import policy
from horizon_policy.trial import measure,eligible
from horizon_policy.pace import load
from map_filter import evaluate as mf
from map_filter.evaluate import stamp,read,save,require
from .learn import HERE,train,inputs
from .ablate import compare

ARMS=('base','gated','direct','first','three')


def infer(paths,obs,speed_model,models):
    values=pace.prepare(obs)
    speed=pace.speed(values,speed_model)
    record=policy.records(paths,values,speed)
    frames,base,x=record
    z=describe(paths,record,values,speed)
    risk=np.where(values[3],models['short'].predict_proba(z)[:,1],-1.)
    high=risk>=.5
    extended=[expanded(u,row) for u,row in zip(x,z,strict=True)]
    scores={}
    for k in ARMS[1:]:
        model=models['old' if k=='gated' else k]
        scored=policy.predictions(frames,extended if k=='direct' else x,model)
        scores[k]=gate(high,scored,.05 if k=='direct' else None)
    out={k:policy.replay(paths,frames,base,scores.get(k,scores['gated']),values[2],speed,
              'base' if k=='base' else 'positive') for k in ARMS}
    return values,record,speed,risk,scores,out


def checked(paths,obs,speed_model,models):
    whole=infer(paths,obs,speed_model,models)
    values,record,speed,risk,scores,out=whole
    t=values[0]
    stop=t[len(t)//2]
    partial=type(obs)(obs.origin,obs.heading,{k:s[s[:,0]<=stop] for k,s in obs.sensors.items()})
    cut,_,v,p,choices,streams=infer(paths,partial,speed_model,models)
    m=len(v)
    require(0<m<len(t),'Truncation')
    np.testing.assert_array_equal(cut[0],t[:m])
    np.testing.assert_array_equal(p,risk[:m])
    np.testing.assert_array_equal(v,speed[:m])
    for k in ARMS:
        if k!='base':
            require(choices[k]==scores[k][:m],'Prefix decisions')
        for j in (0,1):
            np.testing.assert_array_equal(streams[k][j],out[k][j][:m])
    return whole


def run():
    models=train()
    lock=stamp(HERE/'lock.json')
    speed_model=load(5)
    paths,_,walks=mf.validation()
    rows={k:[] for k in ARMS}
    groups={k:{l:Counter(marks=0,displayDifference=0) for l in ['other','recent']} for k in ARMS}
    skipped={k:Counter() for k in ARMS[1:]}
    for n,(obs,y) in enumerate(walks,1):
        values,record,v,_,scores,out=checked(paths,obs,speed_model,models)
        for k,r in measure(values[0],out,y,groups).items():
            rows[k].append(r)
            if k!='base':
                skipped[k].update(compare(paths,record,values,v,scores[k],out['base'],out[k],y))
        if n%8==0:print('Development',n,flush=True)
    old=read(HERE/'../corridor_alarm/report.json')
    arms={}
    for k in ARMS:
        stats=mf.summarize(rows[k],rows['base'])
        d=stats['display']
        del d['meanESS'],d['refreshes']
        if k in ('base','gated','direct'):
            require(stats==old['arms'][k],'Changed control '+k)
        require((d['frames'],d['trips'],d['marks'])==(11932,64,1034),'Coverage')
        if k!='base':
            require((skipped[k]['removed'],skipped[k]['observedLoss'],skipped[k]['observedGain'])==
               (d['starts'],stats['paired']['5']['lost'],stats['paired']['5']['gained']),'Ablations')
        stats['versusGated']=mf.summarize(rows[k],rows['gated'])['paired']
        arms[k]=stats
        print(k,*(d[p] for p in ('hit3','hit5','afterHit','episodes','recovered','starts')),flush=True)
    passed=eligible(arms['three']['display'],arms['gated']['display'])
    require(lock==stamp(HERE/'lock.json') and inputs()==read(HERE/'lock.json')['version'],'Drift')
    save(HERE/'report.json',dict(lock=lock,arms=arms,changes=groups,suppressed=skipped,passed=passed,
                 reusedDevelopment=True,testOpened=False,fieldVerified=False,adopted=False))
    print('Eligible',passed,'Direct losses',skipped['direct'])


if __name__=='__main__':
    run()
