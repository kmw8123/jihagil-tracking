"""Predict, then score with identical radio, motion and map layers across runs."""
from collections import Counter
import json,hashlib,sys
import numpy as np
from threadpoolctl import threadpool_limits
from walk_graph import live_check as live
from . import propagate as g,evaluate as e,check,read,save,stamp,digest,SITES,LOCAL,HERE
r=live.r
KINDS=('original','masked','full')


def version(kind):
    check(kind in KINDS,'Invalid joint method')
    base=stamp('joint.py JOINT.md ../walk_graph/live-full.json ../walk_graph/live_check.py '
               '../walk_graph/live.py display.json')|e.d.version()
    if kind=='full':
        base|=g.version(kind)|stamp('full.json')
    return base|{'../walk_graph/'+k:v for k,v in live.version('full').items()}


def inputs(kind):
    if kind=='full':
        return g.ready('full')
    if kind=='original':
        return e.d.prior.ready('phone')
    return e.d.ready()


def data(kind,s,i,raw,manifest):
    if kind=='original':
        old=e.d.prior.load('phone',s,i,manifest)
        return {k:old[k] for k in ('t','v','base')}
    a={k:raw[k] for k in ('t','v')}
    a['base']=e.d.load(s,i,manifest) if kind=='masked' else g.load(kind,s,i,manifest)
    return a


def path(kind,site,i):
    check(kind in KINDS,'Invalid mode')
    return LOCAL/('joint-'+kind)/g.r.file(site,i).name


def apply(a,p,fresh,atlas,grid,graph):
    peak,power=atlas.decode(p,a['base'][:,2])
    z,q=peak[:,0],power[:,0]
    trail=r.s.field.replay(grid,p,a['base'],a['v'],fresh)
    previous=r.s.recover.apply(a|trail,z,q)
    tracks,_=r.predict.transition.replay(graph,p,a['base'],a['v'],fresh)
    return live.replay(a,previous,r.quality.xy(tracks['raw_graph']),trail['z'],z,q)


def generate(kind):
    src=version(kind)
    manifest=inputs(kind)
    files=g.r.ready()
    prepared=r.g.p.ready()
    name='joint-'+kind
    check(not (HERE/(name+'.json')).exists(),'Existing outputs')
    (LOCAL/name).mkdir(exist_ok=False)
    index={}
    samples=Counter()
    for site in SITES:
        net=r.s.r.load(site)
        grid,keys=r.g.survey(r.g.p.train(site,prepared),net,'research')
        atlas=r.s.Atlas(net)
        graph=r.predict.transition.Map(r.learn.load(site),net)
        for i in range(g.rec.N[site]):
            raw=g.r.load(site,i,files)
            a=data(kind,site,i,raw,manifest)
            job=(site,'validation',i)
            w=r.g.p.load(job,prepared)
            check(not {'POSI','mark','z','f'}&set(w),'Labeled input')
            obs=live.inputs('full',w,job,keys,hashlib.sha256())
            p,fresh=r.predict.score_stream(obs,a,net,'research',keys)
            samples.update(ticks=len(p),walks=1,times=len(np.unique(obs['time'])),
                           ticks_with_reception=int(fresh.sum()),wifi=int((obs['kind']==0).sum()),
                           ble=int((obs['kind']==1).sum()))
            out=apply(a,p,fresh,atlas,grid,graph)
            for k,v in out.items():
                np.testing.assert_array_equal(v[:,2],a['base'][:,2])
                check(np.isfinite(v).all(),'Missing position')
            f=path(kind,site,i)
            with f.open('xb') as stream:
                np.savez_compressed(stream,**out)
            index[f.name]=digest(f)
        print(kind,site,samples['walks'],flush=True)
    check(samples==read('../walk_graph/live-full')['samples'] and src==version(kind)
          and manifest==inputs(kind) and files==g.r.ready() and prepared==r.g.p.ready(),
          'Changed receiver or model')
    f=LOCAL/name/'index.json'
    with f.open('x',encoding='utf8') as out:
        json.dump(index,out,sort_keys=True)
    save(name,dict(source=src,index=digest(f),samples=samples))


def ready(kind):
    name='joint-'+kind
    report=read(name)
    f=LOCAL/name/'index.json'
    check(report['source']==version(kind) and report['index']==digest(f),'Changed predictions')
    return json.loads(f.read_text('utf8'))


def load(kind,s,i,manifest):
    f=path(kind,s,i)
    check(manifest[f.name]==digest(f),'Modified replay')
    with np.load(f,allow_pickle=False) as values:
        return dict(values)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        generate(sys.argv[1])
