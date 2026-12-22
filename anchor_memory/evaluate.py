"""Paired assessment on frozen development replays. No selection from measured endpoints."""
from collections import Counter
import numpy as np
import json
from threadpoolctl import threadpool_limits
from field_turn.audit import details,aggregate
from turn_arrival.evaluate import measure
from . import base as b,control,predict,train


def version():
    return dict(prediction=predict.version(),**{k:b.p.hashfile(b.HERE/(k+'.py')) for k in ('evaluate','control')})


def results(table,tags,diagnostic,i,z,group):
    truth=table['baseline'][:,1].astype(bool)
    same=table['baseline'][:,2].astype(bool)
    d=diagnostic
    covered=(abs(d['z'][i]-z[:,None])<=5.)&d['ok'][i]&same[:,None]
    selected=(abs(d['goal'][i]-z)<=5.)&d['valid'][i]&same
    for k in np.unique(tags):
        a=group.setdefault(str(k),Counter())
        use=tags==k
        def count(x):
            return int((use&x).sum())
        a.update(marks=int(use.sum()),pool=count(covered.any(1)),selected=count(selected),
                 accepted=count(d['accept'][i]),screen_pool=count(covered[:,:9].any(1)),
                 match_pool=count(covered[:,9:].any(1)))
        for key,t in table.items():
            good=t[:,1].astype(bool)
            a[key+'_gain']+=count(good&~truth)
            a[key+'_loss']+=count(truth&~good)


def replay(run,src,attach_job=False):
    old=json.loads((b.c.HERE/'metrics.json').read_text('utf8'))['modes']
    meta=predict.ready()
    data=b.Archive()
    rows={m:[] for m in b.MODES}
    fmt,counts,motion,changes=({m:{} for m in b.MODES} for _ in range(4))
    people=[]
    checks=0
    groups={m:[] for m in b.MODES}
    for job in b.p.pm.jobs():
        w=data.raw(job)
        frozen={}
        for m in b.MODES:
            r=predict.load(job,m,meta)
            s,v,_=data.screen(job,w,m)
            np.testing.assert_allclose(s,r['screen'],rtol=0.,atol=1.e-7)
            args=(job,m) if attach_job else ()
            views,d=run(*args,s,v,r)
            n=len(v)//2
            short={k:x[:n] if k=='screen' else x[:(n+1)//2] for k,x in r.items()}
            a,g=run(*args,s[:n],v[:n],short)
            b.evaluation.prefix(views,d,a,g,n)
            for name,x in views.items():
                if np.max(abs(np.diff(b.xy(x))))>1.50001 or not np.array_equal(x[:,2],s[:,2]):
                    raise ValueError('Motion changed')
            checks+=1
            counts[m].setdefault('requests',Counter()).update({k:int(x.sum()) for k,x in d.items()
                if x.dtype==bool and x.ndim==1})
            measure(dict(screen=s,active=v),views,motion[m],changes[m])
            frozen[m]=(views,d,v)
        with np.load(b.p.pm.source(job),allow_pickle=False) as f:
            y=f['POSI']
        i,z=b.p.pm.clock(w,y)
        people.append(details(job,w,dict(screen=frozen['full'][0]['baseline'],active=frozen['full'][2]),y))
        with np.load(b.p.pm.cache(job,'full'),allow_pickle=False) as f:
            pressure=bool(f['pressure'])
        for m,(views,d,v) in frozen.items():
            item=b.p.c.ctl.score_walk(job,w,views)
            rows[m].append(item)
            if not pressure:
                groups[m].append(item)
            tags=b.tags(w[m],views['baseline'],v,z,i,y[1:,3])
            results(item[1],tags,d,i,z,fmt[m])
    report={}
    for m in b.MODES:
        summary=b.p.c.ctl.summary(rows[m])
        prior=old[m]['scores']['strict']
        if any(summary['baseline'][k]!=v for k,v in prior.items() if k!='vs_baseline'):
            raise ValueError('Strict control changed')
        for k,v in summary.items():
            stat=motion[m][k]
            stat['ratio']=round(stat.pop('distance')/stat.pop('imu'),6)
            if v['missing'] or v['references']!=691 or v['changes']!=98:
                raise ValueError('Missing markers')
            q=v['vs_baseline']['5m']
            print(m,k,v['pass3'],v['pass5'],q['gain'],q['loss'],v['changes_joint'],stat['reverse'],flush=True)
        hands=[t for t in rows[m] if t[0][0] in ('2018','2019')]
        report[m]=dict(scores=summary,motion=motion[m],changes=changes[m],cases=fmt[m],
            strata=aggregate(rows[m],people),counts=counts[m],hands=b.p.c.ctl.summary(hands),
            no_pressure=b.p.c.ctl.summary(groups[m]))
    return dict(source=src,modes=report,checks=checks)


def main():
    src=version()
    log=replay(control.choose,src)
    if src!=version() or log['checks']!=252:
        raise ValueError('Replay mismatch')
    log['training']=train.ready()[0]
    log['prediction_count']=len(predict.ready()['files'])
    b.dump('metrics',log)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
