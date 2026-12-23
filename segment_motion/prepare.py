"""Seal inferred streams for the five development sites without scoring them."""
import json
import numpy as np
from threadpoolctl import threadpool_limits
from pressure_pair import change as c
from history_rank import evaluate as h
from . import read,save,stamp,check,LOCAL,HERE,SITES,digest


def version():
    sources=stamp('PLAN.md __init__.py prepare.py ../pressure_pair/change.json ../pressure_pair/change.py '
                  '../history_rank/metrics.json ../history_rank/evaluate.py ../history_rank/diagnose.py '
                  '../history_rank/estimator.py ../history_rank/train.py ../route_transfer/infer.py')
    check(read('../pressure_pair/change')['source']==c.version(),'Changed control')
    check(read('../history_rank/metrics')['source']==h.version(),'Changed ranker')
    return sources


def path(s,i):
    check(s in SITES and type(i) is int and 0<=i<c.j.g.rec.N[s],'Only selected development walks')
    return LOCAL/f'{s}-{i}.npz'


def ready():
    info=read('streams')
    index=LOCAL/'streams.json'
    check(info['source']==version() and digest(index)==info['index'],'Inputs changed')
    return json.loads(index.read_text('utf8'))


def load(s,i,meta):
    f=path(s,i)
    check(digest(f)==meta[f.name],'Stream changed')
    with np.load(f,allow_pickle=False) as w:
        return dict(w)


def main():
    src=version()
    prior=c.e.d.prior.ready('phone')
    frozen=h.infer.frozen()
    ranker=h.train.load()
    data={}
    for site,i,active,t,views,origin in c.predictions():
        pre=c.e.d.prior.load('phone',site,i,prior)
        np.testing.assert_array_equal(t,pre['t'])
        key=site,i
        check(key not in data,'Repeated walk')
        data[key]=dict(t=t,origin=origin,pressure=bool(active),v=pre['v'],
                       prior=views['prior'],recovery=views['recovery'],policy=views['fusion'])
    print('checked launch policy',len(data),flush=True)
    for s,i,a,view in h.diagnose.inputs('research',frozen):
        x=data[s,i]
        check(not {'mark','POSI','f'}&set(a) and 'ranked' not in x,'Unexpected data')
        np.testing.assert_allclose(x['t'],a['t'],rtol=0.,atol=1.e-6)
        np.testing.assert_allclose(x['origin'],a['origin'],rtol=0.,atol=1.e-8)
        out,_=h.play(ranker,a,view,True)
        x.update(rv=a['v'],early=a['s'],grid=view,ranked=out['strict'][0],z=a['z'],score=a['score'])
        check(all(np.isfinite(y).all() for y in x.values()),'Missing points')
        if not i:
            print('checked research',s,flush=True)
    n=sum(len(x['v']) for x in data.values())
    check(n==56533 and len(data)==63 and all('ranked' in x for x in data.values())
          and src==version() and prior==c.e.d.prior.ready('phone') and frozen==h.infer.frozen(),'Coverage changed')
    LOCAL.mkdir(exist_ok=False)
    index={}
    for key,x in data.items():
        f=path(*key)
        with f.open('xb') as fd:
            np.savez_compressed(fd,**x)
        index[f.name]=digest(f)
    target=LOCAL/'streams.json'
    with target.open('x',encoding='utf8') as f:
        json.dump(index,f,sort_keys=True)
    save('streams',dict(source=src,index=digest(target),walks=len(data),ticks=n,
                        pressure=sum(int(x['pressure']) for x in data.values()),cuts=2*len(data)))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
