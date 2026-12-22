"""Freeze all new causal event predictions before comparing to development markers."""
import numpy as np
from threadpoolctl import threadpool_limits
from .imu import events
from .train import trained
from .storage import (SITE,OUT,pm,features,describe,version,manifest,get,hashfile,
                      save,read,verified)


def path(job):
    if job not in pm.jobs() or job[0]!=SITE:
        raise ValueError('Only development site')
    return OUT/f'event-{job[2]}.npz'


def signature():
    return version('train','predict')


def predict():
    src=signature()
    sig=manifest()
    meta,model=trained()
    log=dict(source=src,weights=meta['weights'],files={},frames=0,checks=0)
    for job in pm.jobs():
        if job[0]!=SITE:
            continue
        d=get(job,sig)
        args=features(job,d['t'])
        x=describe(*args)
        p=model.predict_proba(x)
        e=events(p,meta['chosen'])
        for n in (len(p)//3,2*len(p)//3,len(p)-1):
            early=describe(*(z[:n] for z in args))
            a=model.predict_proba(early)
            np.testing.assert_array_equal(x[:n],early)
            np.testing.assert_array_equal(a,p[:n])
            np.testing.assert_array_equal(events(a,meta['chosen']),e[:n])
            log['checks']+=1
        f=path(job)
        np.savez(f,prob=p,signal=e)
        log['files'][f.name]=hashfile(f)
        log['frames']+=len(p)
    if src!=signature() or len(log['files'])!=24 or log['frames']!=31386 or log['checks']!=72:
        raise ValueError('Incomplete replay')
    save('predict',log)
    print(log['frames'],log['checks'],flush=True)


def predictions():
    info=read('predict')
    if info['source']!=signature() or info['weights']!=read('training')['weights']:
        raise ValueError('Stale prediction files')
    return info


if __name__=='__main__':
    with threadpool_limits(limits=1):
        predict()
