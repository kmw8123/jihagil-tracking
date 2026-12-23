"""Rebuild neural score streams and survey priors with held routes excluded."""
from collections import Counter
from pathlib import Path
import json,sys,time
import numpy as np
from threadpoolctl import threadpool_limits
from motion_radius import learn
from radius_trail import folds,cache
from route_transfer import combined as c
from . import field,LOCAL,MODES,SITES,read,save,source,digest,check

p=learn.p


def version(mode,part):
    check(mode in MODES and part in ('train','validation'),'Out of scope')
    names='PLAN.md __init__.py field.py generate.py ../radius_trail/folds-'+mode+'.json '
    names+='../radius_trail/cache-'+mode+'.json ../motion_radius/fit-'+mode+'.json'
    return source(names)|{'../radius_trail/'+k:v for k,v in
                          (folds.version()|cache.signature(mode)).items()}


def inputs(w,mode):
    keys=['t','mag','valid']
    if mode=='research':
        keys.extend(learn.h.PACKET)
    return {key:w[key] for key in keys}


def observations(w,a,net,mode,keys):
    v=a['v']
    b=a['base']
    np.testing.assert_array_equal(w['t'],a['t'])
    x=learn.features(w,v,b[:,2],keys,mode)
    p=learn.network.forward(x,net)[-1]
    fresh=np.zeros(len(v),bool)
    if mode=='research':
        t=w['t']
        ok=(w['time']>t[0]-.5)&(w['time']<=t[-1])&(w['age']<=5.)&(w['db']>-104.)
        # Count at most one new arrival per time step, regardless of transmitter count.
        fresh[t.searchsorted(w['time'][ok])]=True
    return p,fresh


def survey(rows,net,mode):
    keys=learn.h.channels(rows) if mode=='research' else None
    _,ix,grid,y,_=learn.assemble(rows,keys,mode)
    for k in ('points','centres'):
        np.testing.assert_array_equal(grid[k],net[k])
    freq=np.bincount(ix,minlength=len(y))/len(ix)
    prior=freq@y
    return field.Grid(grid['centres'],prior),keys


def encode(w,a,net,grid,mode,keys,validation):
    sensors=inputs(w,mode)
    p,fresh=observations(sensors,a,net,mode,keys)
    series=field.replay(grid,p,a['base'],a['v'],fresh)
    if validation:
        plain=field.replay(grid,p,a['base'],a['v'],fresh,True)
        n=len(p)//2
        if mode=='research':
            prefix=c.infer.truncate(sensors,n)
        else:
            prefix={k:z[:n] for k,z in sensors.items()}
        short={key:a[key][:n] for key in ('base','t','v')}
        h,g=observations(prefix,short,net,mode,keys)
        np.testing.assert_allclose(h,p[:n],atol=2.e-5,rtol=0.)
        np.testing.assert_array_equal(g,fresh[:n])
        # Prefix on frozen neural probabilities isolates the stateful filter from BLAS batching.
        for original,control in ((series,False),(plain,True)):
            early=field.replay(grid,p[:n],a['base'][:n],a['v'][:n],g,control)
            for k,z in early.items():
                np.testing.assert_allclose(z,original[k][:n],atol=1.e-7,rtol=0.)
        series.update({('plain_'+k):v for k,v in plain.items()})
    return series|{k:a[k] for k in ('t','v','base')}


def path(key,site,i):
    check(site in SITES and key in {s+'-'+m for s in ('train','validation') for m in MODES},
          'Unknown cache')
    return LOCAL/key/f'{site}-{i}.npz'


def load(key,site,i,files):
    f=path(key,site,i)
    check(digest(f)==files[f.name],'Changed field')
    with np.load(f,allow_pickle=False) as d:
        return dict(d)


def ready(mode,part):
    key=part+'-'+mode
    data=read(key)
    f=LOCAL/key/'index.json'
    check(data['source']==version(mode,part) and data['index']==digest(f),'Changed aggregate')
    return json.loads(f.read_text('utf8'))


def training(site,mode,rows):
    meta=read('../radius_trail/folds-'+mode)
    check(meta['source']==folds.version(),'Training code changed')
    for j,ref,qry in folds.split(rows):
        out=folds.folder(site,mode,j)
        info=meta['sites'][site][j]
        manifest=out/'manifest.json'
        weights=out/'local.npz'
        check(digest(manifest)==info['manifest'] and digest(weights)==info['weights'],'Fold changed')
        hashes=json.loads(manifest.read_text('utf8'))
        with np.load(weights,allow_pickle=False) as pack:
            net=dict(pack)
        grid,keys=survey([rows[i] for i in ref],net,mode)
        for i in qry:
            dst=out/f'{i}.npz'
            check(digest(dst)==hashes[dst.name],'Proxy changed')
            with np.load(dst,allow_pickle=False) as pack:
                a={k:pack[k] for k in ('base','v','t')}
            yield i,encode(rows[i],a,net,grid,mode,keys,False)


def development(site,mode,rows,prepared,files):
    net=learn.load(site,mode)
    grid,keys=survey(rows,net,mode)
    for i in range(c.infer.rec.N[site]):
        w=p.load((site,'validation',i),prepared)
        check(not {'mark','z','POSI'}&set(w),'Unexpected labels')
        a=cache.load(site,i,mode,files)
        yield i,encode(w,a,net,grid,mode,keys,True)


def main(mode,part):
    start=time.monotonic()
    src=version(mode,part)
    key=part+'-'+mode
    target=LOCAL/key
    target.mkdir(parents=True,exist_ok=False)
    prepared=p.ready()
    files=cache.ready(mode) if part=='validation' else None
    log={}
    totals=Counter()
    for site in SITES:
        rows=p.train(site,prepared)
        stream=(training(site,mode,rows) if part=='train' else
                development(site,mode,rows,prepared,files))
        for i,record in stream:
            f=path(key,site,i)
            with f.open('xb') as fd:
                np.savez_compressed(fd,**record)
            log[f.name]=digest(f)
            totals.update(walks=1,ticks=len(record['t']),missing=int((~np.isfinite(record['base']).all(1)).sum()))
        print(key,site,totals,round(time.monotonic()-start),flush=True)
    check(src==version(mode,part) and prepared==p.ready(),'Stale input')
    if part=='validation':
        check(files==cache.ready(mode) and totals==dict(walks=63,ticks=56533,missing=0),'Incomplete')
    else:
        check(len(log)==totals['walks']==311,'Incomplete training')
    index=target/'index.json'
    with index.open('x',encoding='utf8') as out:
        json.dump(log,out)
    save(key,dict(source=src,counts=totals,index=digest(index),mode=mode,part=part))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(*sys.argv[1:])
