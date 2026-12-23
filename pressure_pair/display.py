"""Re-score the magnetic and walking candidates using only the new speed and floor."""
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import numpy as np
from threadpoolctl import threadpool_limits
from magnetic_visits import replay as m
from route_transfer import combined as c
from walk_graph import predict as prior
from . import replay,LOCAL,HERE,SITES,save,stamp,read,check,digest


def version():
    extra='display.py masked.json ../walk_graph/stream-phone.json ../walk_graph/predict.py '
    extra+='../magnetic_visits/locate.py ../magnetic_visits/replay.py ../visit_signal/train.py '
    extra+='../visit_signal/training.json ../route_transfer/training.json ../route_transfer/combined.py '
    extra+='../route_transfer/online.py ../route_transfer/online_check.py ../route_transfer/field.py '
    extra+='../route_transfer/infer.py ../radio_shadow/live.py ../radio_shadow/live_check.py'
    return replay.version()|stamp(extra)


@lru_cache(maxsize=1)
def materials(site):
    sig=c.p.ready()
    train=c.p.train(site,sig)
    return sig,m.locate.survey(train),c.infer.field.build(train),m.train.trained()[1],c.infer.train.ready()[1]


def project(site,i,state):
    sig,visits,atlas,vs,models=materials(site)
    w=c.p.load((site,'validation',i),sig)
    check(not {'mark','POSI','z'}&set(w),'Label in query')
    np.testing.assert_array_equal(w['t'],state['t'])
    w=m.locate.clean(w)
    v=state['v']
    for key in ('both','rotation'):
        np.testing.assert_array_equal(state[key][:,2],state['floor'])
    r=m.locate.positions(w,v,state['floor'],visits,vs)
    screen,_=c.infer.live_check.live(state['both'],state['rotation'],v,r)
    scores=c.infer.rank(w,v,screen[:,2],atlas,models,False)
    y=c.online_check.replay('phone',screen,v,scores)[0]
    np.testing.assert_array_equal(y[:,2],state['floor'])
    check(np.isfinite(y).all() and np.max(np.linalg.norm(np.diff(y[:,:2],axis=0),axis=1))<=1.50001,
          'Invalid display or speed')
    return y


def filename(site,i):
    return LOCAL/'display'/replay.file(site,i).name


def worker(job):
    site,i,manifest,frozen=job
    with threadpool_limits(limits=1):
        a=replay.load(site,i,manifest)
        source=prior.load('phone',site,i,frozen)
        np.testing.assert_array_equal(source['t'],a['t'])
        y=project(site,i,a)
        missing=not bool(a['present'])
        if missing:
            np.testing.assert_allclose(source['v'],a['v'],atol=1.e-7,rtol=0.)
            np.testing.assert_allclose(source['base'],y,atol=1.e-6,rtol=0.)
        f=filename(site,i)
        with f.open('xb') as out:
            np.savez_compressed(out,view=y)
        print(site,i+1,flush=True)
        return f.name,digest(f),Counter(walks=1,untouched=int(missing),ticks=len(y),
                    changed_step=int((abs(a['v']-source['v'])>.001).sum()),
                    changed_xy=int((np.linalg.norm(y[:,:2]-source['base'][:,:2],axis=1)>.001).sum()))


def ready():
    doc=read('display')
    f=LOCAL/'display'/'index.json'
    check(doc['source']==version() and doc['index']==digest(f),'Changed display')
    return json.loads(f.read_text('utf8'))


def load(site,i,manifest):
    path=filename(site,i)
    check(manifest[path.name]==digest(path),'Changed display input')
    with np.load(path,allow_pickle=False) as f:
        return f['view']


def main():
    src=version()
    manifest=replay.ready()
    frozen=prior.ready('phone')
    sig=c.p.ready()
    (LOCAL/'display').mkdir(exist_ok=False)
    items=[(s,i,manifest,frozen) for s in SITES for i in range(replay.rec.N[s])]
    total=Counter()
    index={}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for name,sha,stats in pool.map(worker,items):
            index[name]=sha
            total.update(stats)
    check(len(index)==total['walks']==63 and total['untouched']==12 and total['ticks']==56533
          and src==version() and manifest==replay.ready() and sig==c.p.ready()
          and frozen==prior.ready('phone'),'Changed input or coverage')
    f=LOCAL/'display'/'index.json'
    with f.open('x',encoding='utf8') as out:
        json.dump(index,out,sort_keys=True)
    save('display',dict(source=src,index=digest(f),counts=total))


if __name__=='__main__':
    main()
