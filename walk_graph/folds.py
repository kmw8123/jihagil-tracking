"""Build route-exclusive training features. Never read development or test observations."""
import json,sys
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from radius_trail import folds
from moving_grid import generate as g
from . import learn,filter as f,stamp,LOCAL,SITES,read,save,digest,check


def version(mode):
    check(mode in ('phone','research'),'Unknown mode')
    return learn.version()|stamp('calibration.md folds.py filter.py ../moving_grid/generate.py '
                                '../radius_trail/folds-'+mode+'.json ../route_transfer/online.py')|{
            '../radius_trail/'+k:v for k,v in folds.version().items()}


def root(mode):
    check(mode in ('phone','research'),'Unknown mode')
    return LOCAL/('cross-'+mode)


def section(mode,s,rows,j,refs,ix,meta):
    home=folds.folder(s,mode,j)
    active=meta['sites'][s][j]
    check(active['ref']==len(refs) and digest(home/'manifest.json')==active['manifest']
          and digest(home/'local.npz')==active['weights'],'Stale fold')
    with np.load(home/'local.npz',allow_pickle=False) as f0:
        net=dict(f0)
    hashes=json.loads((home/'manifest.json').read_text('utf8'))
    train=[rows[i] for i in refs]
    cells,_=learn.fit(train)
    graph=f.Map(cells,net)
    keys=g.learn.h.channels(train) if mode=='research' else None
    for i in ix:
        sample=home/f'{i}.npz'
        check(digest(sample)==hashes[sample.name],'Changed training survey')
        with np.load(sample,allow_pickle=False) as data:
            a={k:data[k] for k in ('base','v','t')}
        p,fresh=g.observations(g.inputs(rows[i],mode),a,net,mode,keys)
        out,x=f.replay(graph,p,a['base'],a['v'],fresh)
        yield i,a|dict(raw_graph=out['raw_graph'],raw_near=out['raw_near'],
                       x_graph=x['graph'],x_near=x['near'],fresh=fresh)


def main(mode):
    src=version(mode)
    folder=root(mode)
    folder.mkdir(exist_ok=False)
    sig=g.p.ready()
    meta=read('../radius_trail/folds-'+mode)
    check(meta['source']==folds.version(),'Incompatible fold')
    index={}
    stats={}
    for s in SITES:
        rows=g.p.train(s,sig)
        tally=Counter()
        for j,refs,ix in folds.split(rows):
            for i,a in section(mode,s,rows,j,refs,ix,meta):
                dest=folder/f'{s}-{i}.npz'
                with dest.open('xb') as out:
                    np.savez_compressed(out,**a)
                index[dest.name]=digest(dest)
                tally.update(walks=1,ticks=len(a['t']),marks=len(rows[i]['mark'])-1)
        stats[s]=tally
        print(mode,s,tally,flush=True)
    totals=sum(stats.values(),Counter())
    check(totals==dict(walks=311,ticks=139021,marks=4032) and len(index)==311
          and src==version(mode) and sig==g.p.ready(),'Incomplete training')
    manifest=folder/'manifest.json'
    with manifest.open('x',encoding='utf8') as w:
        json.dump(index,w,sort_keys=True)
    save('cross-'+mode,dict(mode=mode,source=src,counts=totals,sites=stats,index=digest(manifest)))


def ready(mode):
    r=read('cross-'+mode)
    p=root(mode)/'manifest.json'
    check(r['source']==version(mode) and r['index']==digest(p),'Stale folds')
    return json.loads(p.read_text('utf8'))


def load(mode,s,i,files):
    check(s in SITES and i in range(g.p.N[s]),'Training only')
    dest=root(mode)/f'{s}-{i}.npz'
    check(digest(dest)==files[dest.name],'Changed fold')
    with np.load(dest,allow_pickle=False) as f:
        return dict(f)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
