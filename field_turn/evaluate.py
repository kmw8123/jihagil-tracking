"""Use the previous trained 12s controller unchanged. No marker clocks in replay."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from track_pool import score,follow,train
from track_pool.score import ctl,verified,MODES,fit
from motion_consistency.evaluate import summarize
from .collect import OUT,HERE,hashfile,pm,read,save,manifest,get
from . import predict,audit

BRANCHES=('power','turn')


def signature():
    return dict(controls=audit.signature(),matches=predict.signature(),
                evaluate=hashfile(HERE/'evaluate.py'),follow=hashfile(HERE.parent/'track_pool'/'follow.py'))


def path(job,mode):
    if job not in pm.jobs() or mode not in MODES:
        raise ValueError('Validation only')
    return OUT/f'views-{job[0]}-{job[2]}-{mode}.npz'


def displays(w,prior,candidates,other,models):
    # The previous relative-turn matcher is unchanged. Replace only the first bank.
    streams={m:dict(baseline=follow.render(w[m],prior[m],'single')[0]) for m in MODES}
    decision={m:{} for m in MODES}
    for modes in [('full','fast'),('sparse',),('none',)]:
        first=w[modes[0]]
        for m in modes[1:]:
            for k in ('level','active','take','fix'):
                np.testing.assert_array_equal(first[k],w[m][k])
            np.testing.assert_array_equal(first['screen'][:,2],w[m]['screen'][:,2])
        screens=np.column_stack([ctl.pos(w[m]['screen']) for m in modes])
        for arm in BRANCHES:
            d=score.initialize(first,candidates[arm],other)
            if modes[0]=='none' and d['q'].any():
                raise ValueError('Unexpected signal')
            z=score.score(d,screens,models)
            for j,m in enumerate(modes):
                b=score.select(z,j)
                for k in ('single','pool'):
                    key=arm if k=='single' else arm+'_pool'
                    streams[m][key],dec=follow.render(w[m],b,k)
                    if k=='single':
                        decision[m][arm]=dec
    return streams,decision


def retrieval(i,y,q,view,decision,matches,w):
    f=y[1:,3]
    s=view['baseline']
    same=s[i,2]==f
    error=abs(ctl.pos(s)[i]-q)
    old=same&(error<=5.)
    result={}
    near={}
    top={}
    for k,a in matches.items():
        ok=(a['level'][i,None]==f[:,None])&(a['route'][i]>0)
        hit=ok&(abs(a['z'][i]-q[:,None])<=5.)
        near[k]=hit.any(1)
        top[k]=hit[np.arange(len(i)),a['route'][i].argmax(1)]
    pre=near['original']|near['relative']
    for title,subset in [('all',np.ones(len(i),bool)),('miss',same&~old),('far',same&(error>=10.))]:
        c=Counter(n=int(subset.sum()),any_previous=int((pre&subset).sum()))
        for k in matches:
            c[k+'_any']=int((near[k]&subset).sum())
            c[k+'_top']=int((top[k]&subset).sum())
            c[k+'_extra']=int((near[k]&~pre&subset).sum())
        for arm in BRANCHES:
            v=decision[arm]
            right=v['available'][i]&(abs(v['z'][i]-q)<=5.)&same
            c[arm+'_selected']=int((subset&right).sum())
            c[arm+'_qualified']=int((subset&right&v['select'][i]).sum())
            for k in (arm,arm+'_pool'):
                success=same&(abs(ctl.pos(view[k])[i]-q)<=5.)
                c[k+'_final']=int((subset&success).sum())
        result[title]=c
    return result


def main():
    src=signature()
    match=predict.matches()
    controls=ctl.load_control()
    priors=score.predictions()
    _,old=ctl.setup()
    rel,relative=score.verified_matches()
    meta,models=train.trained()
    log=dict(source=src,rankers=match['weights'],controller=meta['weights'],
             previous=relative['model'],modes={},files={})
    sig=manifest()
    people=[]
    rows={m:[] for m in MODES}
    stats={m:{} for m in MODES}
    diag={m:{} for m in MODES}
    for n,job in enumerate(pm.jobs()):
        w={m:verified(ctl.path(job,m),controls) for m in MODES}
        p={m:verified(score.file(job,m,False),priors) for m in MODES}
        c={arm:verified(predict.path(job,arm),match['files']) for arm in BRANCHES}
        c['relative']=verified(fit.path(job),rel)
        c['original']=ctl.prediction(job,old)
        views,decision=displays(w,p,c,c['relative'],models)
        for m,a in views.items():
            dest=path(job,m)
            np.savez(dest,**a)
            log['files'][dest.name]=hashfile(dest)
        # Scoring starts here, after the last display position was stored.
        d=get(job,sig)
        with np.load(pm.source(job),allow_pickle=False) as f:
            y=f['POSI']
        people.append(audit.details(job,d,w['full'],y))
        i,q=pm.clock(d,y)
        for m,a in views.items():
            rows[m].append(ctl.score_walk(job,d,a))
            for key,v in a.items():
                stats[m].setdefault(key,Counter()).update(ctl.motion(w[m],v))
            for key,v in retrieval(i,y,q,a,decision[m],c,w[m]).items():
                diag[m].setdefault(key,Counter()).update(v)
        if n%10==9:
            print('replayed',n+1,flush=True)
    for m in MODES:
        print(m,flush=True)
        out=summarize(rows[m],stats[m])
        strata=audit.aggregate(rows[m],people)
        if strata['baseline']!=read('audit')['modes'][m]['single']:
            raise ValueError('Baseline drift')
        print('on misses',dict(diag[m]['miss']),flush=True)
        log['modes'][m]=dict(out,strata=strata,retrieval=diag[m])
    if signature()!=src or len(log['files'])!=252:
        raise ValueError('Source or coverage changed')
    save('evaluation',log)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
