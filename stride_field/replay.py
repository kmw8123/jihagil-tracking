"""Paired evaluation on the existing 63 IPIN development walks."""
from collections import Counter
from pathlib import Path
import json
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from aihub71420.advantage_train import MODEL,source
from aihub71420.advantage import decide
from aihub71420.glide import glide
from aihub71420.brake_eval import motion
from aihub71420.transfer_eval import score_walk,summary
from .records import HERE,pm,OUT,read,load,hashfile,get,manifest
from .predict import path,trained
from .merge import ARMS,align,display
from .gaps import AGE,radio_age
from signal_match.score import seq,known,undirected


def version():
    return {name:hashfile(HERE/(name+'.py')) for name in ('predict','merge','gaps','replay')}


def previous():
    old=read('advantage-eval')
    if old['training']['source']!=source() or hashfile(MODEL)!=old['training']['weights']:
        raise ValueError('Current control not available')
    return old,list(joblib.load(MODEL).values())


def control(job,mode,sig,members):
    w=load(job,mode,sig)
    if mode=='full':
        w['screen']=glide(w,*decide(w,members))
    return w


def prediction(job,sig):
    f=path(job)
    if hashfile(f)!=sig['files'][f.name]:
        raise ValueError('Prediction changed')
    return pm.load(f)


def after(job,d,w,est,views):
    # Diagnostics operate only after display replay.
    with np.load(pm.source(job),allow_pickle=False) as f:
        y=f['POSI']
    i,truth=pm.clock(d,y)
    a=est['route']
    near=a['ok'][i]&(abs(a['position'][i]-truth)<=5.)&(a['level'][i]==y[1:,3])
    def success(s):
        xy=abs(s[i,0]+1j*s[i,1]-truth)<=5.
        return xy&(s[i,2]==y[1:,3])
    base=success(views['baseline'])
    new=success(views['route'])
    enabled=a['ok'][i]
    actual=(abs(views['route'][i,0]-views['baseline'][i,0])+
            abs(views['route'][i,1]-views['baseline'][i,1]))>1.e-5
    ages=radio_age(w['fix'])[i]
    info=Counter(available=int(enabled.sum()),alone_joint=int(near.sum()),
         right_on_failure=int((near&~base).sum()),
         wrong_on_success=int((~near&base&enabled).sum()),changed_at_reference=int(actual.sum()))
    for k,name in enumerate(AGE):
        info[name+'_gains']=int(((ages==k)&new&~base).sum())
        info[name+'_losses']=int(((ages==k)&~new&base).sum())
    keys=seq(y)
    locations,edges,_=known(job[0])
    seen=np.array([undirected(pair) in edges for pair in zip(keys,keys[1:])])
    unseen=np.array([q not in locations for q in keys[1:]])
    for label,test in [('seen_pair',seen),('new_pair',~seen),('new_location',unseen)]:
        info[label+'_n']=int(test.sum())
        info[label+'_base']=int((base&test).sum())
        info[label+'_route']=int((new&test).sum())
        info[label+'_gains']=int((test&new&~base).sum())
        info[label+'_losses']=int((test&~new&base).sum())
    return info


def check():
    sig=manifest()
    fit,_=trained()
    p=json.loads((OUT/'predictions.json').read_text('utf8'))
    if p['model']!=fit['model'] or p['source']!=hashfile(HERE/'predict.py'):
        raise ValueError('Regenerate magnetic candidates')
    old,members=previous()
    prev=read('timing')
    result=dict(training=fit,control=old['training']['weights'],development=sig['validation'],
                diagnostic_arm='route',
                code=version(),gaps=json.loads((OUT/'gaps.json').read_text('utf8')),modes={})
    sets={m:[] for m in pm.MODES}
    moves={m:{key:Counter() for key in ('baseline',*ARMS)} for m in pm.MODES}
    audits={m:Counter() for m in pm.MODES}
    for job in pm.jobs():
        d=get(job,sig)
        data=prediction(job,p)
        est={arm:align(data,arm) for arm in ARMS}
        for mode in pm.MODES:
            w=control(job,mode,prev,members)
            views={'baseline':w['screen']}
            for key in ARMS:
                views[key]=display(w,est[key])
            for key,v in views.items():
                moves[mode][key].update(motion(w,v))
            sets[mode].append(score_walk(job,d,views))
            audits[mode].update(after(job,d,w,est,views))
    for mode,rows in sets.items():
        scores=summary(rows)
        hands=summary([r for r in rows if r[0][0] in ('2018','2019')])
        counts=moves[mode]
        for key,value in scores.items():
            c=counts[key]
            if c['ticks']!=56533 or value['floor_count']!=scores['baseline']['floor_count']:
                raise ValueError('Invalid motion')
            c['distance_ratio']=round(c.pop('distance')/c.pop('imu'),5)
            print(mode,key,value['pass3'],value['pass5'],value['changes_joint'],value['p90_m'],
                value['vs_baseline']['5m'],c['reverse'],flush=True)
        for part,s in [('scores',scores),('hand_protocol',hands)]:
            for k,v in old['modes'][mode][part]['glide'].items():
                if k!='vs_baseline' and s['baseline'][k]!=v:
                    raise ValueError('Reference drift')
        result['modes'][mode]=dict(scores=scores,hands=hands,motion=counts,diagnostics=audits[mode])
        print(mode,dict(audits[mode]),flush=True)
    if version()!=result['code']:
        raise ValueError('Changed replay logic')
    (OUT/'replay.json').write_text(json.dumps(result,indent=2,allow_nan=False),'utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        check()
