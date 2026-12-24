"""Use precomputed lattices with existing online locations and freeze all outputs."""
from collections import Counter
import json
import numpy as np
from threadpoolctl import threadpool_limits
from corridor_posterior import inputs,field
from level_trace import study as lt
from . import fit,controller as ctl,read,stamp,check,save,digest,LOCAL,ALL


def version():
    return fit.version()|stamp('now.json time.json fit.json DISPLAY.md replay.py controller.py '
        '../corridor_posterior/inputs.py ../corridor_posterior/inputs.json ../level_trace/model.py '
        '../level_trace/study.py ../level_trace/aggregate.json ../route_transfer/site17.py '
        '../survey_reverse/cross.py ../survey_reverse/cross-external.json ../route_transfer/online.py')


def additional():
    idx=lt.site.ready()
    nets,meta=lt.model.fit({s:lt.site.training(s,idx) for s in lt.site.SITES})
    check(meta==read('../level_trace/aggregate')['training'],'Trace model')
    locked,_=lt.replay(nets,meta,idx)
    return {(s,lt.site.codes(s,'validation').index(k)):(t,origin,out['trace'])
            for s,k,t,origin,out,_,_ in locked}


def validate(b,paths,early,n):
    for k,r in paths.items():
        np.testing.assert_allclose(r[:n],early[k],rtol=0.,atol=1.e-7,equal_nan=True)
        np.testing.assert_array_equal(b[:,2],r[:,2])
        np.testing.assert_array_equal(np.isfinite(r),np.isfinite(b))
        np.testing.assert_array_equal(b[0],r[0])
        valid=np.flatnonzero(np.isfinite(r).all(1))
        if len(valid)>1:
            rate=abs(np.diff(field.coords(r[valid])))/np.diff(valid)
            check(rate.max()<=1.50001,'Velocity')


def filename(mode,s,i):
    return LOCAL/('screen-'+inputs.path(mode,s,i).name)


def main():
    src=version()
    models=fit.load()
    idx=inputs.ready()
    hashes={}
    totals={}
    for mode in ALL:
        counts=Counter()
        data=additional() if mode=='external' else {}
        for s,i,w in inputs.rows(mode,idx):
            n=len(w['t'])
            d=field.stream(w,n)
            if mode=='external':
                t,origin,b=data.pop((s,i))
                np.testing.assert_allclose(w['t'],t,rtol=0.,atol=1.e-7)
                np.testing.assert_allclose(w['origin'],origin,rtol=0.,atol=1.e-7)
                d['base']=b
            paths=ctl.replay(d,models)
            half=ctl.replay(field.stream(d,n//2),models)
            validate(d['base'],paths,half,n//2)
            f=filename(mode,s,i)
            result=paths|dict(t=w['t'],origin=w['origin'])
            if f.exists():
                with np.load(f,allow_pickle=False) as a:
                    for k,v in result.items():
                        np.testing.assert_array_equal(v,a[k])
            else:
                with f.open('xb') as out:
                    np.savez(out,**result)
            hashes[f.name]=digest(f)
            counts.update(walks=1,ticks=n,prefix=1,
                invalid=int((~field.parts(d)[0]).sum()),missing=int((~np.isfinite(d['base'][:,2])).sum()))
        check(not data,'Missing additional walks')
        totals[mode]=counts
        print(mode,dict(counts),flush=True)
    check(version()==src and len(hashes)==261,'Freeze scope')
    f=LOCAL/'index.json'
    if f.exists():
        check(json.loads(f.read_text('utf8'))==hashes,'Changed index')
    else:
        f.write_text(json.dumps(hashes,sort_keys=True),'utf8')
    save('freeze',dict(source=src,index=digest(f),totals=totals))


def frozen(mode):
    d=read('freeze')
    f=LOCAL/'index.json'
    check(mode in ALL and d['source']==version() and d['index']==digest(f),'Output freeze')
    hashes=json.loads(f.read_text('utf8'))
    for s,i,w in inputs.rows(mode,inputs.ready()):
        f=filename(mode,s,i)
        check(hashes[f.name]==digest(f),'Output changed')
        with np.load(f,allow_pickle=False) as a:
            np.testing.assert_array_equal(w['t'],a['t'])
            yield s,i,dict(t=a['t'],origin=a['origin'],base=a['previous']),{k:a[k] for k in ctl.ARMS}


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
