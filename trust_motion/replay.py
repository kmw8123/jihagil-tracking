"""Freeze all forecasts independently of development markers."""
import json
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from survey_reverse import cross,replay as upstream
from corridor_posterior import inputs
from . import features as ft,fit,train,policy,stamp,check,read,save,LOCAL,digest

MODES=('research','external')


def version():
    return fit.version()|stamp('fit.json weights.json replay.py ../survey_reverse/freeze-external.json '
        '../survey_reverse/freeze-research.json ../corridor_posterior/inputs.json '
        '../altitude_transfer/aggregate.json ../altitude_transfer/pressure.py ../altitude_transfer/study.py')


def predict(model,base,v,raw,q):
    alt=ft.proposal(base,v,raw,q)
    x=ft.features(base,alt,v,raw,q)
    u=fit.trees.predict(model,x)
    paths={'previous':base.copy(),'always':alt}
    for k in policy.ARMS[2:]:
        paths[k]=policy.apply(base,alt,u,k)
    return paths


def rows(mode,model):
    extra=mode=='external'
    data=cross.levels() if extra else {(s,i):d for s,i,d in inputs.rows(mode,inputs.ready())}
    for s,i,w in upstream.rows(mode):
        d=data.pop((s,i))
        t=w['t']
        b=w['previous'] if extra else d['base']
        np.testing.assert_allclose(d[0] if extra else d['t'],t,rtol=0.,atol=1.e-7)
        if not extra:
            np.testing.assert_allclose(w['origin'],d['origin'],rtol=0.,atol=1.e-7)
        args=(b,w['v'],w['raw_augmented'],w['q_augmented'])
        out=predict(model,*args)
        n=len(t)//2
        early=predict(model,*(a[:n] for a in args))
        for k in policy.ARMS:
            np.testing.assert_allclose(out[k][:n],early[k],rtol=0.,atol=1.e-7,equal_nan=True)
        if extra:
            _,p,start,net,choice=d
            f=cross.pressure.correct(t,b,p,start,net,choice)[:,2]
            part=cross.pressure.correct(t[:n],b[:n],p[p[:,0]<=t[n-1]],start,net,choice)
            np.testing.assert_array_equal(f[:n],part[:,2])
            for a in out.values():
                a[:,2]=f
        yield s,i,dict(t=t,origin=w['origin'],**out)
    check(not data,'Unused inputs')


def main():
    src=version()
    model=fit.load()
    meta={}
    idx={}
    for mode in MODES:
        counts=Counter()
        for s,i,d in rows(mode,model):
            name=f'forecast-{mode}-{s}-{i}.npz'
            idx[name]=train.store(name,d)
            counts.update(walks=1,ticks=len(d['t']),cuts=1,
                          gaps=int((~np.isfinite(d['previous'][:,2])).sum()))
        meta[mode]=counts
        print(mode,dict(counts),flush=True)
    f=LOCAL/'outputs.json'
    if f.exists():
        check(json.loads(f.read_text('utf8'))==idx,'Forecasts changed')
    else:
        f.write_text(json.dumps(idx,sort_keys=True),'utf8')
    check(src==version() and len(idx)==72,'Replay mismatch')
    save('freeze',dict(source=src,meta=meta,index=digest(f)))


def frozen(mode):
    f=LOCAL/'outputs.json'
    d=read('freeze')
    check(mode in MODES and d['source']==version() and digest(f)==d['index'],'Forecast mismatch')
    idx=json.loads(f.read_text('utf8'))
    for s in upstream.wp.sites(mode):
        for i in range(upstream.wp.count(s)):
            file=LOCAL/f'forecast-{mode}-{s}-{i}.npz'
            check(idx[file.name]==digest(file),'Forecast changed')
            with np.load(file,allow_pickle=False) as a:
                yield s,i,dict(t=a['t'],origin=a['origin'],base=a['previous']),{k:a[k] for k in policy.ARMS}


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
