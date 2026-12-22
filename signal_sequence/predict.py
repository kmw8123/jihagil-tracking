"""Blind candidate retrieval on each incoming half second. Never read validation coordinates."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from . import history as h,prepare as p,pair,train

MODES=('full','sparse','none')


def version():
    return dict(training=train.version(),predict=p.hashfile(p.HERE/'predict.py'))


def file(job,m):
    if job not in p.pm.jobs() or m not in MODES:
        raise ValueError('Development only')
    return p.OUT/f'stream-{job[0]}-{job[2]}-{m}.npz'


def survey(year,files):
    rows=p.train(year,files)
    keys=h.channels(rows)
    return keys,h.join([h.marker(w,keys) for w in rows])


def run(w,v,f,m,keys,bank,models):
    x=h.encode(w,v,f,np.arange(len(v)),keys,m)
    z=np.zeros((len(v),h.TOP),complex)
    score=np.zeros(z.shape,'f4')
    mask=np.zeros(z.shape,bool)
    has_signal=np.any(x['wifi_unit'][:,:2],axis=(1,2))|np.any(x['ble_unit'][:,:2],axis=(1,2))
    for key,on in [('joint',True),('motion',False)]:
        rows=np.flatnonzero(has_signal==on)
        if not len(rows):
            continue
        q=h.pick(x,rows)
        for sl,b,ok,a in pair.batches(q,bank,on):
            values=np.zeros(ok.shape,'f4')
            if ok.any():
                values[ok]=models[key].predict(a[ok]).clip(0.,1.)
            i=rows[sl]
            score[i]=values
            z[i]=np.where(ok,b,0j)
            mask[i]=ok
    if m=='none' and has_signal.any():
        raise ValueError('Hidden signal used')
    return dict(z=z,score=score,valid=mask,radio=has_signal)


def truncate(w,n):
    take=w['time']<=w['t'][n-1]
    return {k:w[k][take] for k in (*h.PACKET,'selected')}|{k:w[k][:n] for k in ('t','mag','valid')}


def main():
    meta,models=train.trained()
    files=p.ready()
    ctrl=p.c.load('control')
    src=version()
    out=dict(source=src,weights=meta['weights'],files={},checks=0,counts={m:Counter() for m in MODES})
    year=None
    for i,job in enumerate(p.pm.jobs()):
        if job[0]!=year:
            year=job[0]
            keys,bank=survey(year,files)
        w=p.load(job,files)
        d=p.c.inputs(job,ctrl['files'])
        np.testing.assert_array_equal(d['full'][:,2],d['fast'][:,2])
        np.testing.assert_array_equal(w['v'][p.c.MODES.index('full')],w['v'][p.c.MODES.index('fast')])
        for m in MODES:
            f=d[m][:,2]
            v=w['v'][p.c.MODES.index(m)]
            r=run(w,v,f,m,keys,bank,models)
            n=min(len(v)//2,128)
            check=run(truncate(w,n),v[:n],f[:n],m,keys,bank,models)
            for k,x in check.items():
                np.testing.assert_allclose(x,r[k][:n],atol=1.e-6,rtol=0)
            out['checks']+=1
            path=file(job,m)
            np.savez(path,**r)
            out['files'][path.name]=p.hashfile(path)
            out['counts'][m].update(ticks=len(v),with_signal=int(r['radio'].sum()),
                candidates=int(r['valid'].sum()),high=int((r['score'].max(1)>.7).sum()))
        if i%10==0:
            print('walks',i+1,out['counts']['full'],flush=True)
    if out['checks']!=189 or version()!=src or len(out['files'])!=189:
        raise ValueError('Incomplete replay')
    p.dump('predictions',out)
    print(out['counts'])


def ready():
    a=p.read('predictions')
    if a['source']!=version() or a['weights']!=train.trained()[0]['weights']:
        raise ValueError('Mismatched predictions')
    return a


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
