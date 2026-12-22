"""Predict changes on every tick without access to evaluation marker times."""
import numpy as np
from threadpoolctl import threadpool_limits
from . import train
from .storage import (OUT,pm,hashfile,version,read,save,inputs,sensors,base,MODES,
                      evaluate,verified)
from .features import prepare,choices,K


def signature():
    return dict(version('predict'),train=train.signature(),controls=evaluate.signature())


def path(job,mode):
    if job not in pm.jobs() or mode not in MODES:
        raise ValueError('Only development walks')
    return OUT/f'proposal-{job[0]}-{job[2]}-{mode}.npz'


def score(data,models,batch=512):
    n=len(data['ok'])
    result=dict(z=np.empty((n,K),complex),ok=np.empty((n,K),bool))
    for k in models:
        result[k]=np.zeros((n,K,2),'f4')
    for start in range(0,n,batch):
        part=slice(start,min(n,start+batch))
        z,ok,x=choices(data,np.arange(part.start,part.stop))
        result['z'][part]=z
        result['ok'][part]=ok
        if ok.any():
            for k,model in models.items():
                result[k][part][ok]=model.predict_proba(x[ok])[:,1:]
    return result


def predictions():
    meta=read('predict')
    if (meta['source']!=signature() or meta['weights']!=read('train')['weights']
            or len(meta['files'])!=len(pm.jobs())*len(MODES)):
        raise ValueError('Rebuild proposals')
    return meta


def main():
    src=signature()
    sig=inputs()
    meta,models=train.trained()
    log=dict(source=src,weights=meta['weights'],files={},checks=0,ticks=0)
    for j,job in enumerate(pm.jobs()):
        raw=sensors(job,sig)
        for mode in MODES:
            w=base(job,mode,sig)
            data=prepare(w,raw['original'],raw['relative'])
            if mode=='none' and data['q'].any():
                raise ValueError('Wireless evidence in masked replay')
            p=score(data,models)
            if j%10==0:
                # Recompute with a truncated walk, including the reset clock and NMS.
                n=max(1,len(w['active'])//3)
                def cut(a):
                    return {k:v[:n] for k,v in a.items() if np.ndim(v) and len(v)==len(w['active'])}
                earlier=score(prepare(cut(w),cut(raw['original']),cut(raw['relative'])),models,87)
                for k in p:
                    np.testing.assert_array_equal(p[k][:n],earlier[k])
                log['checks']+=1
            dst=path(job,mode)
            np.savez(dst,**p)
            log['files'][dst.name]=hashfile(dst)
            log['ticks']+=len(p['z'])
        if j%15==14:
            print('predicted',j+1,flush=True)
    if (src!=signature() or len(log['files'])!=252 or log['ticks']!=56533*4
            or log['checks']!=28):
        raise ValueError('Incomplete predictions')
    save('predict',log)
    print('verified',log['checks'],log['ticks'])


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
