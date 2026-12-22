"""Score frozen per-tick decisions and diagnose avoidable losses separately."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from field_turn import audit
from motion_consistency.evaluate import summarize
from . import predict
from .controller import POLICIES,render
from .train import LEADS,outcomes
from .storage import (pm,read,save,version,base,inputs,MODES,verified,get,
                      previous,ctl,hashfile,HERE)


def signature():
    return dict(version('controller','evaluate'),predict=predict.signature(),
                previous=hashfile(HERE.parent/'field_turn'/'metrics.json'))


def diagnostics(w,p,dec,i,q,f):
    """Post-hoc potential at the training leads. Never used to choose actual actions."""
    s=w['screen']
    u=ctl.pos(s)
    v=w['active']
    move=np.cumsum(v)
    valid=(s[:,2]==w['level'])&~w['take']&np.isfinite(s).all(1)
    start=np.maximum.accumulate(np.where(np.r_[True,~valid[:-1]|~valid[1:]|
                                           (s[1:,2]!=s[:-1,2])],np.arange(len(v)),0))
    right=s[i,2]==f
    correct=abs(u[i]-q)<=5.
    t=i[:,None]-LEADS
    idx,lead=np.nonzero((t>=start[i,None])&(valid[i]&right)[:,None])
    t=t[idx,lead]
    code=outcomes(u[t],p['z'][t],t,i[idx],v,move,q[idx],correct[idx])
    best=dec['key'][t]
    chosen=code[np.arange(len(t)),best]
    flags={'can_gain':((code==1)&p['ok'][t]).any(1),
           'rank_gain':(chosen==1)&p['ok'][t,best],
           'selected_gain':(chosen==1)&dec['select'][t],
           'selected_loss':(chosen==2)&dec['select'][t],
           'started_gain':(chosen==1)&dec['started'][t],
           'started_loss':(chosen==2)&dec['started'][t]}
    info=Counter({k:len(np.unique(idx[flag])) for k,flag in flags.items()})
    info.update(same_floor=int(right.sum()),xy_miss=int((right&~correct).sum()))
    return info


def main():
    src=signature()
    pred=predict.predictions()
    controls=previous()['evaluation']['modes']
    sig=inputs()
    people=[]
    log=dict(source=src,weights=pred['weights'],modes={})
    records={m:[] for m in MODES}
    stats={m:{} for m in MODES}
    counts={m:{} for m in MODES}
    diag={m:Counter() for m in MODES}
    for j,job in enumerate(pm.jobs()):
        d=get(job,sig['records'])
        frozen={}
        for m in MODES:
            w=base(job,m,sig)
            p=verified(predict.path(job,m),pred['files'])
            views=dict(baseline=w['screen'])
            for name in POLICIES:
                views[name],dec=render(w,p,name)
                if name=='main':
                    main_dec=dec
                counts[m].setdefault(name,Counter()).update(
                    selected=int(dec['select'].sum()),starts=int(dec['started'].sum()),
                    active=int(dec['active'].sum()),
                    shifted=int((abs(ctl.pos(views[name])-ctl.pos(w['screen']))>1.e-5).sum()))
            frozen[m]=w,p,views,main_dec
        with np.load(pm.source(job),allow_pickle=False) as f:
            y=f['POSI']
        i,q=pm.clock(d,y)
        people.append(audit.details(job,d,frozen['full'][0],y))
        for m,(w,p,views,dec) in frozen.items():
            ref=verified(ctl.path(job,m),sig['w'])
            for name,view in views.items():
                stats[m].setdefault(name,Counter()).update(ctl.motion(ref,view))
            diag[m].update(diagnostics(w,p,dec,i,q,y[1:,3]))
            records[m].append(ctl.score_walk(job,d,views))
        if j%15==14:
            print('replayed',j+1,flush=True)
    for m in MODES:
        print(m,flush=True)
        out=summarize(records[m],stats[m])
        out.update(strata=audit.aggregate(records[m],people))
        for key in ('scores','motion','hands','strata'):
            if out[key]['baseline']!=controls[m][key]['baseline']:
                raise ValueError('Baseline drift '+key)
        print(diag[m],counts[m]['main'],flush=True)
        log['modes'][m]=dict(out,diagnostic=diag[m],decisions=counts[m])
    if src!=signature():
        raise ValueError('Code changed')
    save('evaluation',log)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
