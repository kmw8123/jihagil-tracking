"""Restore train-only models in RAM. Compare on the same previously used development walks."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import numpy as np
from graph_walker import pace
from horizon_policy import policy as hp
from horizon_policy.trial import measure,eligible
from horizon_policy.pace import load
from corridor_alarm import learn
from corridor_alarm.features import expanded,describe
from corridor_alarm.live import gate
from map_filter import evaluate as mf
from map_filter.evaluate import require,stamp,read,save
from .live import replay,MODES
from .diagnose import compare

HERE=Path(__file__).resolve().parent
OLD=HERE/'../corridor_return/report.json'
GROUPS=('gated','direct')
def key(k,m):
    return k if m=='original' else k+'_'+m
ARMS=['base']+[key(k,m) for k in GROUPS for m in MODES]


def inputs():
    names=['PLAN.md','live.py','diagnose.py','trial.py','../corridor_alarm/lock.json',
           '../corridor_return/report.json','../corridor_return/outcomes.py',
           '../corridor_return/ablate.py','../horizon_policy/trial.py']
    return {k:stamp(HERE/k) for k in names}


def infer(paths,obs,model,fit):
    values=pace.prepare(obs)
    t,_,yaw,valid,_=values
    v=pace.speed(values,model)
    record=hp.records(paths,values,v)
    frames,shadow,x=record
    z=describe(paths,record,values,v)
    risk=np.where(valid,fit['short'].predict_proba(z)[:,1],-1.)
    wide=[expanded(u,r) for u,r in zip(x,z,strict=True)]
    choices=dict(gated=gate(risk>=.5,hp.predictions(frames,x,fit['old'])),
                 direct=gate(risk>=.5,hp.predictions(frames,wide,fit['direct']),.05))
    out=dict(base=hp.replay(paths,frames,shadow,choices['gated'],yaw,v,'base'))
    counts={}
    for k,p in choices.items():
        for m in MODES:
            name=key(k,m)
            out[name],counts[name]=replay(paths,frames,shadow,p,yaw,v,risk,m)
            if m=='original':
                old=hp.replay(paths,frames,shadow,p,yaw,v,'positive')
                for u,w in zip(old[:2],out[k][:2],strict=True):
                    np.testing.assert_array_equal(u,w)
                require(old[2]==out[k][2],'Unchanged policy')
    return t,risk,choices,out,counts,(frames,shadow,yaw,v)


def checked(paths,obs,model,fit):
    whole=infer(paths,obs,model,fit)
    t,risk,choices,out,_,_=whole
    until=t[len(t)//2]
    short=type(obs)(obs.origin,obs.heading,{k:s[s[:,0]<=until] for k,s in obs.sensors.items()})
    cut,p,c,u,_,_=infer(paths,short,model,fit)
    n=len(cut)
    require(0<n<len(t),'Clock')
    np.testing.assert_array_equal(cut,t[:n])
    np.testing.assert_array_equal(p,risk[:n])
    for name in choices:
        require(c[name]==choices[name][:n],'Causal proposals')
    for name in out:
        for j in (0,1):
            np.testing.assert_array_equal(out[name][j][:n],u[name][j])
    return whole


def run():
    frozen=inputs()
    with patch.object(learn,'save') as save_lock:
        models=learn.train()
        save_lock.assert_called_once()
        file,lock=save_lock.call_args.args
        require(file==learn.HERE/'lock.json' and lock==read(file),'Model mismatch')
    require(inputs()==frozen,'Source changed')
    save(HERE/'lock.json',dict(inputs=frozen,weights=lock['weights']))
    digest=stamp(HERE/'lock.json')
    model=load(5)
    paths,_,walks=mf.validation()
    rows={k:[] for k in ARMS}
    changed={k:{g:Counter() for g in ('recent','other')} for k in ARMS}
    blocks={k:Counter() for k in ARMS[1:]}
    causes={k:Counter() for k in GROUPS}
    for i,(obs,y) in enumerate(walks,1):
        t,risk,scores,out,counts,(frames,shadow,yaw,v)=checked(paths,obs,model,models)
        for k,row in measure(t,out,y,changed).items():
            rows[k].append(row)
        for k,q in counts.items():
            blocks[k].update(q)
        for k in GROUPS:
            causes[k].update(compare(paths,frames,shadow,scores[k],yaw,v,risk,t,out['base'],out[k],y))
        if i%8==0:print('Walks',i,flush=True)
    old=read(OLD)
    arms={}
    for k,r in rows.items():
        q=mf.summarize(r,rows['base'])
        d=q['display']
        del d['meanESS'],d['refreshes']
        q['versusGated']=mf.summarize(r,rows['gated'])['paired']
        if k in ['base',*GROUPS]:
            require(q==old['arms'][k],'Mismatch '+k)
        if k in GROUPS:
            a,c=old['suppressed'][k],causes[k]
            require((a['removed'],a['restored'],a['lostGain'])==
                    (c['starts'],c['singleRestored'],c['singleErased']),'Removal control')
        require((d['marks'],d['trips'],d['frames'])==(1034,64,11932),'Coverage')
        arms[k]=q
        print(k,d['hit3'],d['hit5'],d['starts'],flush=True)
    passed=eligible(arms['gated_both']['display'],arms['gated']['display'])
    require(digest==stamp(HERE/'lock.json') and inputs()==frozen,'Source drift')
    save(HERE/'report.json',dict(arms=arms,proposals=blocks,removed=causes,passed=passed,lock=digest,
         reusedDevelopment=True,testOpened=False,fieldVerified=False,adopted=False))
    print(causes,passed)


if __name__=='__main__':
    run()
