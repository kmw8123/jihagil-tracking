"""Public development comparison after adding the 24-candidate passage network."""
import json
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from .crossfit import read,verified,hashfile,HERE,OUT
from . import passages,score,train,follow,evaluate
from .score import MODES,ctl,fit
from motion_consistency.evaluate import summarize

EXTRA=('check','extend','passages')


def signature():
    return dict(evaluation=evaluate.signature(),
                passage_model=hashfile(HERE.parent/'passage_match'/'dense.npz'),
                **{k:hashfile(HERE/(k+'.py')) for k in ('extra','passages')})


def run(w,p,j,u):
    views={'baseline':w['screen']}
    count=Counter()
    views['pool']=follow.render(w,p,'pool')[0]
    for k in EXTRA:
        v,info=follow.render(w,passages.choose(p,u,j,k),'pool')
        views[k]=v
        count[k]=int(info['active'].sum())
    return views,count


def main():
    files=score.predictions()
    controls=ctl.load_control()
    _,sig=ctl.setup()
    new,_=score.verified_matches()
    log=dict(source=signature(),modes={})
    meta,models=train.trained()
    log['weights']=meta['weights']
    rows={k:[] for k in MODES}
    moves={k:{} for k in MODES}
    counts={k:Counter() for k in MODES}
    active={k:Counter() for k in MODES}
    probes={}
    inputs=ctl.manifest()
    for idx,job in enumerate(ctl.pm.jobs()):
        data=ctl.get(job,inputs)
        w={m:verified(ctl.path(job,m),controls) for m in MODES}
        a=ctl.prediction(job,sig)
        b=verified(fit.path(job),new)
        views={}
        for modes in [('full','fast'),('sparse',),('none',)]:
            mode=modes[0]
            d=score.initialize(w[mode],a,b)
            distribution=ctl.pm.prediction(job,mode,'dense')
            probes[str(idx)+'-'+mode]=hashfile(distribution)
            ref=ctl.pm.load(distribution)
            f=verified(score.file(job,mode,False),files)
            z=np.column_stack([ctl.pos(w[m]['screen']) for m in modes])
            u=passages.add(d,ref,z,f,models)
            for j,m in enumerate(modes):
                p=f if not j else verified(score.file(job,m,False),files)
                np.testing.assert_array_equal(p['z'],f['z'])
                views[m],events=run(w[m],p,j,u)
                active[m].update(events)
        with np.load(ctl.pm.source(job),allow_pickle=False) as s:
            y=s['POSI']
        i,q=ctl.pm.clock(data,y)
        hard=evaluate.hard_set(w,i,q,y[1:,3])
        for m in MODES:
            scores=ctl.score_walk(job,data,views[m])
            for k,v in views[m].items():
                moves[m].setdefault(k,Counter()).update(ctl.motion(w[m],v))
                counts[m][k]+=int((hard&scores[1][k][:,1].astype(bool)).sum())
            rows[m].append(scores)
        if idx%15==14:
            print('walks',idx+1,flush=True)
    for mode in MODES:
        print(mode)
        s=summarize(rows[mode],moves[mode])
        log['modes'][mode]=dict(s,hard=counts[mode],active=active[mode])
        print('of 32 failures',counts[mode])
    if log['source']!=signature() or len(probes)!=189:
        raise ValueError('Incomplete comparison')
    (OUT/'passages-local.json').write_text(json.dumps(probes,indent=2),'utf8')
    log['inputs']=hashfile(OUT/'passages-local.json')
    (OUT/'extra.json').write_text(json.dumps(log,indent=2,allow_nan=False),'utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
