"""Fit local position networks on one set of routes and generate proposal streams on others."""
from collections import Counter
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from motion_radius import learn
from signal_match.gate import folds
from signal_match.score import undirected,seq
from wall_field import control
from . import LOCAL,MODES,SITES,source,save,read,digest,check,peaks

p=learn.p


def version():
    return source('PLAN.md folds.py peaks.py __init__.py ../signal_match/gate.py '
                  '../signal_match/score.py ../wall_field/control.py ../field_timing/proxy.py '
                  '../aihub71420/advantage_data.py') | {
        '../motion_radius/'+k:v for k,v in learn.provenance().items()}


def split(rows):
    markers=[w['mark'] for w in rows]
    ids=[undirected(seq(m)) for m in markers]
    groups=folds(markers)%2
    for j in range(2):
        ref=np.flatnonzero(groups!=j)
        qry=np.flatnonzero(groups==j)
        check(len(ref)>0 and len(qry)>0 and not {ids[i] for i in ref}&{ids[i] for i in qry},
              'Repeated route')
        yield j,ref,qry


def folder(site,mode,j):
    check(mode in MODES and site in SITES and j in (0,1),'Unknown split')
    return LOCAL/('oof-'+site+'-'+mode+'-'+str(j))


def entry(w,base,atlas,keys,mode):
    np.testing.assert_array_equal(w['t'],base['t'])
    np.testing.assert_array_equal(w['v'],base['v'])
    prior=base['on' if mode=='research' else 'off']
    sensors={k:w[k] for k in (('t','mag','valid')+
           (() if mode=='phone' else ('time','age','db','kind','source')))}
    z,q=atlas.infer(sensors,w['v'],prior[:,2],keys,mode)
    return dict(t=w['t'],base=prior,v=w['v'],z=z,q=q)


def build(site,mode,rows,files,j,ref,qry):
    out=folder(site,mode,j)
    out.mkdir(parents=True,exist_ok=False)
    bank=[rows[i] for i in ref]
    keys=learn.h.channels(bank) if mode=='research' else None
    x,labels,grid,y,used=learn.assemble(bank,keys,mode)
    params=learn.fit(x,y,labels)
    atlas=peaks.Atlas(grid|params)
    weights=out/'local.npz'
    np.savez_compressed(weights,**grid,**params)
    stats=Counter()
    hashes={}
    for i in qry:
        w=rows[i]
        base=control.inputs((site,'train',int(i)),files)
        data=entry(w,base,atlas,keys,mode)
        dst=out/f'{i}.npz'
        np.savez_compressed(dst,**data)
        hashes[dst.name]=digest(dst)
        stats.update(walks=1,frames=len(data['t']),missing=int((~np.isfinite(data['base']).all(1)).sum()),
                     marks=len(w['mark'])-1)
    with (out/'manifest.json').open('x',encoding='utf8',newline='\n') as f:
        import json
        json.dump(hashes,f)
    info=dict(ref=len(ref),used=used,frames=len(x),classes=y.shape[1],weights=digest(weights),
              query=dict(stats),manifest=digest(out/'manifest.json'))
    print(mode,site,j,'ref',len(ref),'query',stats['walks'],'marks',stats['marks'],flush=True)
    return info


def process(mode):
    src=version()
    prepared=p.ready()
    control_set=control.load('control')
    check(control_set['source']==control.source(),'Changed proxy inputs')
    sites={}
    for site in SITES:
        rows=p.train(site,prepared)
        sites[site]=[build(site,mode,rows,control_set['files'],j,ref,qry)
                     for j,ref,qry in split(rows)]
    check(src==version() and prepared==p.ready(),'Changed training inputs')
    check(sum(x['query']['marks'] for groups in sites.values() for x in groups)==4032,'Survey total')
    save('folds-'+mode,dict(source=src,epochs=learn.EPOCHS,mode=mode,sites=sites))


def training(mode):
    import json
    meta=read('folds-'+mode)
    check(meta['source']==version() and meta['mode']==mode,'Stale training')
    prepared=p.ready()
    for site in SITES:
        rows=p.train(site,prepared)
        for j,ref,qry in split(rows):
            out=folder(site,mode,j)
            f=out/'manifest.json'
            info=meta['sites'][site][j]
            check(info['manifest']==digest(f) and info['weights']==digest(out/'local.npz'),'Changed fold')
            hashes=json.loads(f.read_text('utf8'))
            for i in qry:
                dst=out/f'{i}.npz'
                check(hashes[dst.name]==digest(dst),'Changed proposal')
                with np.load(dst,allow_pickle=False) as pack:
                    yield dict(pack),rows[i]['mark'],rows[i]['z']


if __name__=='__main__':
    with threadpool_limits(limits=1):
        process(sys.argv[1])
