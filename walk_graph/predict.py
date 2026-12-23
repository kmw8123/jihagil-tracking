"""Build private graph predictions from local development sensors. No grading labels."""
import sys,json
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from moving_grid import after,external as ext,generate as g,evaluate as e
from . import learn,filter as transition,LOCAL,SITES,EXTRA,MODES,stamp,save,check,digest,read


def version(mode):
    check(mode in MODES,'Unknown mode')
    return learn.version()|stamp('filter.py predict.py fit.json ../moving_grid/after-'+mode+'.json')|{
        '../moving_grid/'+k:v for k,v in after.version(mode).items()}


def sites(mode):
    return EXTRA if mode=='external' else SITES


def count(s):
    return len(ext.site.codes(s,'validation')) if s in EXTRA else g.c.infer.rec.N[s]


def network(s,mode):
    if mode!='external':
        return g.learn.load(s,mode)
    file=ext.LOCAL/'extra-float'/(s+'-net.npz')
    check(digest(file)==read('../moving_grid/external')['sites'][s]['weights'],'Changed 2017 weights')
    with np.load(file,allow_pickle=False) as f:
        return dict(f)


def data(mode,s,sig,base):
    if mode=='external':
        for i,(_,w) in enumerate(ext.site.validation(s,sig)):
            yield i,w,ext.load(s,i)
    else:
        for i in range(count(s)):
            w=g.p.load((s,'validation',i),sig)
            yield i,w,e.cache.load(s,i,mode,base)


def inputs(mode):
    if mode=='external':
        return ext.site.ready(),None
    return g.p.ready(),e.cache.ready(mode)


def score_stream(w,a,net,mode,keys):
    check(not {'mark','z','POSI'}&set(w),'Labeled walk')
    sensor='phone' if mode=='phone' else 'research'
    signals=g.inputs(w,sensor)
    probs,fresh=g.observations(signals,a,net,sensor,keys)
    half=len(probs)//2
    short=({k:v[:half] for k,v in signals.items()} if mode=='phone' else g.c.infer.truncate(signals,half))
    h,q=g.observations(short,{k:v[:half] for k,v in a.items()},net,sensor,keys)
    np.testing.assert_allclose(h,probs[:half],rtol=0.,atol=2.e-5)
    np.testing.assert_array_equal(q,fresh[:half])
    return probs,fresh


def compare(graph,p,a,fresh):
    def run(j):
        return transition.replay(graph,p[:j],a['base'][:j],a['v'][:j],fresh[:j])
    n=len(p)//2
    out,stats=run(len(p))
    for x,y in zip(run(n),(out,stats),strict=True):
        for k in x:
            np.testing.assert_allclose(x[k],y[k][:n],rtol=0.,atol=1.e-7,equal_nan=True)
    return out|{'x_'+k:v for k,v in stats.items()}


def path(mode,s,i):
    check(mode in MODES and s in sites(mode) and i in range(count(s)),'Development only')
    return LOCAL/mode/f'{s}-{i}.npz'


def main(mode):
    src=version(mode)
    sig=inputs(mode)
    (LOCAL/mode).mkdir(exist_ok=False)
    hashes={}
    totals=Counter()
    for s in sites(mode):
        net=network(s,mode)
        graph=transition.Map(learn.load(s),net)
        keys=g.learn.h.channels(learn.rows_for(s,sig[0])) if mode!='phone' else None
        for i,w,view in data(mode,s,*sig):
            a={k:view[k] for k in ('base','v','t')}
            p,fresh=score_stream(w,a,net,mode,keys)
            out=compare(graph,p,a,fresh)
            dst=path(mode,s,i)
            with dst.open('xb') as f:
                np.savez_compressed(f,**a,**out,fresh=fresh,origin=view['origin'],
                                    gyro=view['gyro'] if mode=='external' else True)
            hashes[dst.name]=digest(dst)
            totals.update(walks=1,ticks=len(p),missing=int((~np.isfinite(a['base']).all(1)).sum()))
        print(mode,s,dict(totals),flush=True)
    expected=(9,14739,13) if mode=='external' else (63,56533,0)
    check(len(hashes)==expected[0] and tuple(totals[k] for k in ('walks','ticks','missing'))==expected
          and src==version(mode) and sig==inputs(mode),'Replay coverage')
    manifest=LOCAL/mode/'index.json'
    with manifest.open('x',encoding='utf8') as f:
        json.dump(hashes,f,sort_keys=True)
    save('stream-'+mode,dict(source=src,mode=mode,index=digest(manifest),counts=totals))


def ready(mode):
    doc=read('stream-'+mode)
    manifest=LOCAL/mode/'index.json'
    check(doc['source']==version(mode) and doc['mode']==mode and digest(manifest)==doc['index'],
          'Stale predictions')
    return json.loads(manifest.read_text('utf8'))


def load(mode,s,i,files):
    dst=path(mode,s,i)
    check(digest(dst)==files[dst.name],'Prediction mismatch')
    with np.load(dst,allow_pickle=False) as f:
        return dict(f)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
