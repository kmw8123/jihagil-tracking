"""Causal point ranking. No use of development endpoint times or coordinates."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
from threadpoolctl import threadpool_limits
from signal_sequence import history as h,early,predict as old
from . import pool,train
from .train import HERE,OUT,p

MODES=('full','sparse','none')


def version():
    return dict(training=train.version(),predict=p.hashfile(HERE/'predict.py'))


def path(job,m):
    if job not in p.pm.jobs() or m not in MODES:
        raise ValueError('Training or test file not allowed')
    return OUT/f'point-{job[0]}-{job[2]}-{m}.npz'


def run(w,v,f,m,keys,banks,models):
    x=pool.encode(w,v,f,np.arange(len(v)),keys,m)
    radio=early.active(x)
    if m=='none' and radio.any():
        raise ValueError('Hidden signal')
    size=(len(v),h.TOP)
    rec=dict(z=np.zeros(size,complex),valid=np.zeros(size,bool),radio=radio,
        single=np.zeros(size,'f4'),multi=np.zeros(size,'f4'))
    for enabled,name in ((True,'joint'),(False,'motion')):
        ids=np.flatnonzero(radio==enabled)
        if not len(ids):
            continue
        for idx,z,a,n in pool.batches(h.pick(x,ids),banks,enabled):
            i=ids[idx]
            col=slice(0,z.shape[1])
            rec['z'][i,col]=z
            rec['valid'][i,col]=True
            for kind,model in models[name].items():
                feats=a[:,:,:n] if kind=='single' else a
                q=model.predict(feats.reshape(-1,feats.shape[2])).reshape(z.shape)
                rec[kind][i,col]=np.clip(q,0.,1.)
    return rec


def worker(year):
    with threadpool_limits(limits=1):
        meta,models=train.trained()
        files=p.ready()
        ctrl=p.c.load('control')['files']
        rows=p.train(year,files)
        keys,banks=pool.survey(rows,range(len(rows)))
        out={}
        for job in p.pm.jobs():
            if job[0]!=year:
                continue
            w=p.load(job,files)
            raw=p.c.inputs(job,ctrl)
            for m in MODES:
                v=raw['v'][p.c.MODES.index(m)]
                f=raw[m][:,2]
                if m=='full':
                    np.testing.assert_array_equal(v,raw['v'][p.c.MODES.index('fast')])
                    np.testing.assert_array_equal(f,raw['fast'][:,2])
                x=run(w,v,f,m,keys,banks,models)
                n=min(137,len(f)//2)
                first=run(old.truncate(w,n),v[:n],f[:n],m,keys,banks,models)
                for k,row in first.items():
                    np.testing.assert_allclose(row,x[k][:n],atol=1.e-6,rtol=0)
                here=path(job,m)
                np.savez(here,**x)
                out[here.name]=p.hashfile(here)
        print('recorded',year,len(out),flush=True)
        return meta['weights'],out


def main():
    src=version()
    meta,_=train.trained()
    files={}
    with ProcessPoolExecutor(max_workers=2) as ex:
        for digest,group in ex.map(worker,p.YEARS):
            if digest!=meta['weights']:
                raise ValueError('Model change')
            files.update(group)
    if len(files)!=189 or src!=version():
        raise ValueError('Incomplete predictions')
    train.dump(OUT/'outputs.json',dict(source=src,weights=meta['weights'],files=files))
    print('passed 189 prefix checks')


def ready():
    a=json.loads((OUT/'outputs.json').read_text('utf8'))
    if a['weights']!=train.trained()[0]['weights'] or a['source']!=version() or len(a['files'])!=189:
        raise ValueError('Predictions changed')
    return a


def load(job,m,meta):
    return p.c.verified(path(job,'full' if m=='fast' else m),meta['files'])


if __name__=='__main__':
    main()
