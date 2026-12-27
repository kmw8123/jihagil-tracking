"""Bounded display and hidden alarm branches. No labels or future observations."""
import numpy as np
from graph_walker import pace
from map_filter.evaluate import require
from horizon_policy import policy
from .learn import MODELS
from .features import describe,expanded

ARMS=('base','positive','gated','direct')


def gate(alarm,ranked,minimum=None):
    require(len(alarm)==len(ranked),'Schedule')
    return [(p,float(score)) if flag and p is not None and
            (score>0 if minimum is None else score>=minimum) else (None,0.)
            for flag,(p,score) in zip(alarm,ranked,strict=True)]


def predict(paths,obs,speed_model,fitted):
    values=pace.prepare(obs)
    t,_,yaw,ok,_=values
    speed=pace.speed(values,speed_model)
    record=policy.records(paths,values,speed)
    frames,base,x=record
    z=describe(paths,record,values,speed)
    scores={}
    for name,(_,width) in MODELS.items():
        p=fitted[name].predict_proba(z[:,:width])[:,1]
        scores[name]=np.where(ok,p,-1.)
    old=policy.predictions(frames,x,fitted['old'])
    extended=[expanded(xi,zi) for xi,zi in zip(x,z,strict=True)]
    direct=policy.predictions(frames,extended,fitted['direct'])
    flags=scores['short']>=.5
    choices={'base':old,'positive':old,'gated':gate(flags,old),'direct':gate(flags,direct,.05)}
    out={k:policy.replay(paths,frames,base,v,yaw,speed,'base' if k=='base' else 'positive')
         for k,v in choices.items()}
    return t,scores,out


def checked(paths,obs,speed_model,fitted):
    full=predict(paths,obs,speed_model,fitted)
    t,scores,out=full
    cutoff=t[len(t)//2]
    sub=type(obs)(obs.origin,obs.heading,{k:s[s[:,0]<=cutoff] for k,s in obs.sensors.items()})
    times,first,short=predict(paths,sub,speed_model,fitted)
    m=len(times)
    require(0<m<len(t),'Prefix length')
    np.testing.assert_array_equal(times,t[:m])
    for name,p in first.items():
        np.testing.assert_array_equal(p,scores[name][:m])
    for name,arm in short.items():
        for j in (0,1):
            np.testing.assert_array_equal(arm[j],out[name][j][:m])
    return full
