"""Exploratory RF-dependent display, without access to the evaluation mode."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from field_turn import audit,radio,evaluate as previous_views
from motion_consistency.evaluate import summarize
from . import sources,predict
from .controller import render,decide
from .storage import (inputs,pm,base,verified,version,read,save,ctl,get,MODES,previous)


def signature():
    return dict(version('adaptive'),sources=sources.signature(),prior=radio.signature())


def switch(raw,baseline,alternative):
    rule=radio.Availability()
    out,on=zip(*(rule.step(*args) for args in zip(baseline,alternative,
               np.isfinite(raw[:,3]),strict=True)))
    return np.asarray(out),np.asarray(on)


def persistent(baseline,alternative,on):
    # Require the existing poor-reception criterion to hold for one more window.
    out=baseline.copy()
    run=0
    point=None
    used=np.zeros(len(on),bool)
    for i,(s,a,weak) in enumerate(zip(baseline,alternative,on,strict=True)):
        run=run+1 if weak else 0
        used[i]=run>=25
        goal=complex(*(a if used[i] else s)[:2])
        if point is None:
            point=goal
        point+=radio.cap(goal-point,1.5)
        out[i,:2]=(point.real,point.imag)
    return out,used


def replay(w,p,old):
    decision=decide(p,1.)
    allowed=sources.subset(p,decision,sources.GROUPS['magnetic'])
    magnetic,_=render(w,allowed,'equal')
    s=w['screen']
    power=old['power_pool']
    np.testing.assert_array_equal(s,old['baseline'])
    out=dict(baseline=s)
    for key,target in [('power',power),('magnetic',magnetic),('blend',(power+magnetic)*.5)]:
        out[key],on=switch(w['fix'],s,target)
    out['persistent'],used=persistent(s,(power+magnetic)*.5,on)
    return out,on,used


def main():
    src=signature()
    sig=inputs()
    meta=predict.predictions()
    ref=previous()['radio']['modes']
    log=dict(source=src,weights=meta['weights'],modes={})
    people=[]
    stats={m:{} for m in MODES}
    rows={m:[] for m in MODES}
    count={m:Counter() for m in MODES}
    delay={m:Counter() for m in MODES}
    for j,job in enumerate(pm.jobs()):
        d=get(job,sig['records'])
        prepared={}
        for m in MODES:
            w=base(job,m,sig)
            p=verified(predict.path(job,m),meta['files'])
            old=verified(previous_views.path(job,m),sig['views'])
            prepared[m]=replay(w,p,old)
            for key,v in prepared[m][0].items():
                stats[m].setdefault(key,Counter()).update(ctl.motion(w,v))
        with np.load(pm.source(job),allow_pickle=False) as f:
            y=f['POSI']
        i,_=pm.clock(d,y)
        people.append(audit.details(job,d,w,y))
        for m,(views,on,used) in prepared.items():
            rows[m].append(ctl.score_walk(job,d,views))
            count[m].update(ticks=int(on.sum()),markers=int(on[i].sum()))
            delay[m].update(ticks=int(used.sum()),markers=int(used[i].sum()))
    for m in MODES:
        print(m,count[m],flush=True)
        out=summarize(rows[m],stats[m])
        out.update(strata=audit.aggregate(rows[m],people),activation=count[m],delayed=delay[m])
        for key in ('scores','hands','motion','strata'):
            for control in ('baseline','power'):
                if out[key][control]!=ref[m][key][control]:
                    raise ValueError('Switch drift '+key)
        if out['activation']!=ref[m]['activation']:
            raise ValueError('Availability drift')
        log['modes'][m]=out
    if signature()!=src:
        raise ValueError('Changed switch')
    save('adaptive',log)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
