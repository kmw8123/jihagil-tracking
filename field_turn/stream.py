"""Check fast/single streamed decisions and score causal sensor prefixes at late ticks."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from track_pool import score,follow
from track_pool.score import ctl,verified
from .collect import OUT,HERE,hashfile,pm,save,manifest,get,source,target,local,prepared
from .inertial import sense
from . import predict,audit
from .pattern import spatial,encode,pick
from .train import trained,survey


def signature():
    return dict(control=audit.signature(),prediction=predict.signature(),stream=hashfile(HERE/'stream.py'),
                follow=hashfile(HERE.parent/'track_pool'/'follow.py'))


def passed(w,p):
    """Receive only the current two candidates, reliability and incumbent scores."""
    c=follow.Follow()
    keep=[0,follow.K]
    for n,(s,v,ok) in enumerate(zip(w['screen'],w['active'],p['usable'],strict=True)):
        reliability=(p['route'][n]+p['session'][n])*.5
        idx=max(keep,key=lambda k:reliability[k] if p['ok'][n,k] else -1.)
        ready=(p['ok'][n,idx] and reliability[idx]>=.65 and reliability[idx]-reliability[-1]>=.30)
        yield c.step(s,v,ok,ready,p['z'][n,idx],p['g'][n,idx])


def prefix_check(job,d,obs,bank,models,sig):
    t=d['t']
    whole=local(job,obs)
    cached=verified(predict.path(job,'turn'),sig['files'])
    with np.load(source(job),allow_pickle=False) as f,np.load(target(job),allow_pickle=False) as b:
        streams=f['ACCE'],f['GYRO'],b['MAGN']
    with np.load(pm.cache(job,'none'),allow_pickle=False) as a:
        v=a['active']
        level=a['prior'][:,2]
    checked=0
    for n in (len(t)//2,3*len(t)//4,len(t)-1):
        cropped=[x[x[:,0]<=t[n-1]] for x in streams]
        partial=sense(t[:n],*cropped)
        for k,x in partial.items():
            np.testing.assert_allclose(x,whole[k][:n],atol=1.e-6,rtol=0.)
        # Only features in the last bounded 64 input ticks are needed.
        start=max(0,n-64)
        x=encode(spatial(v[start:n],level[start:n],pick(partial,slice(start,None))))
        actual=predict.estimate(pick(x,[-1]),bank,models,'turn')
        # A tied zero-score candidate can have an arbitrary unused coordinate.
        for k in ('route','session','level'):
            np.testing.assert_allclose(actual[k][0],cached[k][n-1],atol=1.e-6,rtol=0.)
        use=actual['route'][0]>0
        np.testing.assert_allclose(actual['z'][0,use],cached['z'][n-1,use],atol=1.e-6,rtol=0.)
        checked+=int(use.any())
    return checked


def main():
    sig=signature()
    files=score.predictions()
    controls=ctl.load_control()
    manifests=manifest()
    info=prepared()
    models,rankers=trained()
    retrieved=predict.matches()
    previous=None
    totals=Counter()
    worst=0.
    for j,job in enumerate(pm.jobs()):
        year=job[0]
        if year!=previous:
            bank=encode(survey(year,models))
            previous=year
        w=verified(ctl.path(job,'fast'),controls)
        p=verified(score.file(job,'fast',False),files)
        batch,dec=follow.render(w,p,'single')
        out,accept,active=(np.array(a) for a in zip(*passed(w,p)))
        np.testing.assert_array_equal(accept,dec['accept'])
        np.testing.assert_array_equal(active,dec['active'])
        np.testing.assert_allclose(out,batch,rtol=0.,atol=1.e-6)
        worst=max(worst,float(np.max(np.linalg.norm(out-batch,axis=1))))
        d=get(job,manifests)
        valid=prefix_check(job,d,info,bank,rankers,retrieved)
        totals.update(ticks=len(batch),active=int(active.sum()),walks=1,checks=3,nonempty=valid,
                      changes=int((np.diff(out[:,2])!=0.).sum()))
        if j%15==14:
            print(j+1,dict(totals),flush=True)
    if sig!=signature() or totals['ticks']!=56533 or totals['checks']!=189 or not totals['nonempty']:
        raise ValueError('Unexpected replay')
    save('stream',dict(source=sig,counts=totals,worst=worst))
    print(worst,dict(totals))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
