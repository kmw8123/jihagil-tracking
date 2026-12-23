"""Choose a branch from the launch-time barometer only. No lookahead."""
import hashlib
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from tracking.motion import median_pressure
from . import joint as j,posterior as post,evaluate as e,stamp,check,read,save,SITES


def version():
    return j.version('full')|post.version()|stamp('POLICY.md policy.py ../tracking/motion.py '
                           'posterior.json joint-original.json joint-full.json post_score.py stability.json')


def available(t,pressure):
    if (not np.isfinite(t) or pressure.ndim!=2 or pressure.shape[1]!=2 or
            not np.isfinite(pressure[:,0]).all() or (np.diff(pressure[:,0])<0).any()):
        raise ValueError('Invalid pressure timestamps')
    z=pressure[:pressure[:,0].searchsorted(t,side='right')]
    z=z[np.isfinite(z[:,1])&(z[:,1]>0.)]
    return bool(np.isfinite(median_pressure(z,np.array([t]))[0]))


def main():
    src=version()
    sig=post.ready()
    mr=j.g.r.ready()
    original=j.ready('original')
    frozen=e.d.prior.ready('phone')
    files=j.r.g.p.ready()
    rows=[]
    totals=Counter()
    for site in SITES:
        materials=None
        for i in range(j.g.rec.N[site]):
            job=(site,'validation',i)
            with np.load(j.g.rec.source(site,i),allow_pickle=False) as f:
                start=f['POSI'][0,0]
                pressure=f['PRES']
            active=available(start,pressure)
            check(active==available(start,pressure[pressure[:,0]<=start]),'Future pressure')
            branch=j.g.r.load(site,i,mr)
            check(active==bool(branch['present']),'Late pressure not covered by this experiment')
            old=j.load('original',site,i,original)['fusion']
            if active:
                y=old
            else:
                if materials is None:
                    net=j.r.s.r.load(site)
                    grid,keys=j.r.g.survey(j.r.g.p.train(site,files),net,'research')
                    graph=j.r.predict.transition.Map(j.r.learn.load(site),net)
                    materials=(net,grid,keys,graph,j.r.s.Atlas(net))
                net,grid,keys,graph,atlas=materials
                seed=post.load(site,i,sig)
                a=dict(t=branch['t'],base=seed,v=branch['v'])
                w=j.r.g.p.load(job,files)
                obs=j.live.inputs('full',w,job,keys,hashlib.sha256())
                p,fresh=j.r.predict.score_stream(obs,a,net,'research',keys)
                y=j.apply(a,p,fresh,atlas,grid,graph)['fusion']
                np.testing.assert_array_equal(seed[:,2],y[:,2])
            origin=e.d.prior.load('phone',site,i,frozen)['origin']
            totals.update(e.counts(y))
            totals.update(barometer=int(active))
            rows.append(e.row(site,i,branch['t'],origin,active,dict(masked=old,policy=y)))
    results=e.subset(rows)
    ref=read('joint')['results']['fusion']
    other=read('stability')['results']['fusion']
    for key,v in results.items():
        chosen=other[key]['filtered'] if key=='absent' else ref[key]['scores']['original']
        check(v['scores']['masked']==ref[key]['scores']['original'] and
              (key=='all' or v['scores']['policy']==chosen),'Different selection')
    check(totals['barometer']==51 and totals['walks']==63 and src==version() and
          post.ready()==sig and j.g.r.ready()==mr and
          j.ready('original')==original and e.d.prior.ready('phone')==frozen and
          j.r.g.p.ready()==files,'Changed reports')
    print(results['all'],totals,flush=True)
    save('policy',dict(source=src,counts=totals,groups=results))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
