"""Exploratory source ablations after reading the primary scores. Same development walks."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from field_turn import audit
from motion_consistency.evaluate import summarize
from . import evaluate,predict
from .controller import render,decide,POLICIES
from .storage import (inputs,pm,base,verified,version,read,save,ctl,get,MODES)

# Keep or skip the original winning action. Never promote the runner-up.
GROUPS={'magnetic':(0,1,2,3),'radio':(4,),'inertial':(5,6),'external':(0,1,2,3,4)}
RULES=('main','once','equal')


def signature():
    return dict(version('sources'),evaluation=evaluate.signature())


def subset(p,decision,slots):
    keep=np.isin(decision['key'],slots)&decision['select']
    return dict(p,ok=p['ok']&keep[:,None])


def replays(w,p):
    output=dict(baseline=w['screen'])
    counts={}
    for rule in RULES:
        d=decide(p,POLICIES[rule][0])
        for group,slots in GROUPS.items():
            key=rule+'_'+group
            view,choice=render(w,subset(p,d,slots),rule)
            if not np.array_equal(choice['select'],d['select']&np.isin(d['key'],slots)):
                raise ValueError('Winner changed')
            output[key]=view
            counts[key]=Counter(selected=int(choice['select'].sum()),
                                starts=int(choice['started'].sum()),active=int(choice['active'].sum()))
    return output,counts


def main():
    src=signature()
    sig=inputs()
    meta=predict.predictions()
    ref=read('evaluation')
    if ref['source']!=evaluate.signature() or ref['weights']!=meta['weights']:
        raise ValueError('Prediction source changed')
    log=dict(source=src,weights=meta['weights'],modes={})
    people=[]
    stats={m:{} for m in MODES}
    rows={m:[] for m in MODES}
    events={m:{} for m in MODES}
    for j,job in enumerate(pm.jobs()):
        d=get(job,sig['records'])
        views={}
        for m in MODES:
            w=base(job,m,sig)
            p=verified(predict.path(job,m),meta['files'])
            views[m],counts=replays(w,p)
            for key,c in counts.items():
                events[m].setdefault(key,Counter()).update(c)
            control=verified(ctl.path(job,m),sig['w'])
            for key,v in views[m].items():
                stats[m].setdefault(key,Counter()).update(ctl.motion(control,v))
        with np.load(pm.source(job),allow_pickle=False) as f:
            people.append(audit.details(job,d,w,f['POSI']))
        for m in MODES:
            rows[m].append(ctl.score_walk(job,d,views[m]))
        if j%15==14:
            print('replayed',j+1,flush=True)
    for m in MODES:
        print(m,flush=True)
        out=summarize(rows[m],stats[m])
        for rule in RULES:
            c=events[m]
            independent=sum(c[rule+'_'+k]['selected'] for k in ('magnetic','radio','inertial'))
            if independent!=ref['modes'][m]['decisions'][rule]['selected']:
                raise ValueError('Different selections')
        out.update(strata=audit.aggregate(rows[m],people),decisions=events[m])
        log['modes'][m]=out
    if signature()!=src:
        raise ValueError('Changed comparison')
    save('sources',log)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
