"""Replay features at a one-second cadence. Persist predictions outside source control."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from threadpoolctl import threadpool_limits
from . import base as b,features as f,train


def version():
    return dict(train=train.version(),predict=b.p.hashfile(b.HERE/'predict.py'))


def path(job,m):
    if job not in b.p.pm.jobs() or m not in b.MODES:
        raise ValueError('Development only')
    return b.OUT/f'{job[0]}-{job[2]}-{m}.npz'


def run(s,v,r,models):
    state=f.prepare(s,v,r)
    data=[]
    for k in range(0,len(r['ticks']),96):
        j=np.arange(k,min(k+96,len(r['ticks'])))
        loc,ok,x=f.candidates(state,r,j)
        gap=abs(loc-state['z'][j,None])
        valid=ok&(gap>=.75)&(gap<=35.)
        quality=np.zeros(ok.shape,dtype='f4')
        gain=np.full(ok.shape,-2.,'f4')
        if valid.any():
            values=x[valid]
            quality[valid]=models['quality'].predict(values).clip(0.,1.)
            gain[valid]=models['gain'].predict(values).clip(-2.,1.)
        data.append(dict(z=np.where(valid,loc,0j),ok=valid,score=quality,gain=gain))
    return {k:np.concatenate([a[k] for a in data]) for k in data[0]}


def worker(jobs):
    with threadpool_limits(limits=1):
        data=b.Archive()
        meta,models=train.ready()
        out={}
        for j,job in enumerate(jobs):
            w=data.raw(job)
            for m in b.MODES:
                s,v,r=data.screen(job,w,m)
                a=run(s,v,r,models)
                n=min(151,len(s)//2)
                first=run(s[:n],v[:n],{key:x[:(n+1)//2] for key,x in r.items()},models)
                for k,x in first.items():
                    np.testing.assert_allclose(x,a[k][:len(x)],atol=1.e-6,rtol=0)
                here=path(job,m)
                np.savez(here,**a,screen=s)
                out[here.name]=b.p.hashfile(here)
            if not j%5:
                print('predicted',len(out),'of',4*len(jobs),flush=True)
        return meta['weights'],out


def main():
    src=version()
    outputs={}
    jobs=list(b.p.pm.jobs())
    weights=train.ready()[0]['weights']
    with ProcessPoolExecutor(max_workers=3) as ex:
        for key,obj in ex.map(worker,[jobs[i::3] for i in range(3)]):
            if key!=weights:
                raise ValueError('Weights changed')
            outputs.update(obj)
    if len(outputs)!=252 or version()!=src:
        raise ValueError('Incomplete cases')
    (b.OUT/'prediction.json').write_text(json.dumps(dict(source=src,weights=weights,files=outputs)),'utf8')
    print('predictions',len(outputs))


def ready():
    a=json.loads((b.OUT/'prediction.json').read_text('utf8'))
    if version()!=a['source'] or a['weights']!=b.p.hashfile(train.MODEL) or len(a['files'])!=252:
        raise ValueError('Invalid replay')
    return a


def load(job,m,meta):
    return b.p.c.verified(path(job,m),meta['files'])


if __name__=='__main__':
    main()
