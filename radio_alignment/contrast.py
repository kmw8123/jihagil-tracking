"""Check station-sector geometry with same-level radio similarity. Never fit to signal."""
import json
from pathlib import Path
import argparse
import os
import numpy as np

from . import audit as a
from .geometry import require, platform_cases, read, shapes

OUT = a.HERE/'contrast.json'


def score(q,k):
    require(q.ndim==2 and k.ndim==2 and q.shape[1]==k.shape[1] and
            len(q) and len(k) and np.isfinite(q).all() and np.isfinite(k).all(),
            'Invalid signal arrays')
    def norm(v):
        z = np.clip(v.astype('f4')+100.,0.,75.)
        return z/np.maximum(1.,np.linalg.norm(z,axis=1,keepdims=True))
    q,k = norm(q), norm(k)
    overlap = (q>0).astype('f4')@(k>0).astype('f4').T
    return np.where(overlap>=3,np.minimum(1.,q@k.T)*np.sqrt(np.minimum(1.,overlap/8.)),0.)


def pairs(sim):
    # Discard ties in either direction before checking displacement. No spatial filtering.
    require(sim.ndim==2 and 0 not in sim.shape and np.isfinite(sim).all(),'Invalid similarity')
    top = sim.max(1)
    winner = sim.argmax(1)
    unique = (sim==top[:,None]).sum(1)==1
    take = (top>=.55)&unique
    i = np.flatnonzero(take)
    j = winner[i]
    rev = (sim==sim.max(0,keepdims=True)).sum(0)==1
    mutual = (sim.argmax(0)[j]==i)&rev[j]
    return i,j,mutual


def evaluate(db, codes, level, code, variants):
    ix = np.flatnonzero(codes==code)
    choices = dict(other_group=(codes!=code)&(level==level[ix[0]]),
                   same_group=codes==code)
    result = {}
    for k,mask in choices.items():
        target = np.flatnonzero(mask)
        sim = score(db[ix],db[target])
        # Exclude exact duplicate signal vectors, including self-pairs in positive controls.
        _,pool = np.unique(db,axis=0,return_inverse=True)
        identical = pool[ix,None]==pool[None,target]
        sim[identical] = 0.
        i,j,mutual = pairs(sim)
        counts = dict(queries=len(ix), references=len(target),
                      above=int((sim.max(1)>=.55).sum()), unique=len(i), mutual=int(mutual.sum()),
                      distinct=int(len(np.unique(j))))
        for name,z in variants.items():
            d = np.linalg.norm(z[ix[i]]-z[target[j]],axis=1)
            counts[name] = dict(all_unique=a.describe(d),mutual=a.describe(d[mutual]))
        result[k] = counts
    return result


def verify(doc):
    require(doc['source']==a.hashes(a.HERE,['contrast.py','geometry.py','audit.py','aggregate.json']),
            'Contrast source changed')
    require(set(doc['areas'])=={'AB01','AB02'} and doc['binding_allowed'] is False,
            'Station areas or quarantine status changed')
    for pair in doc['areas'].values():
        for group in ('same_group','other_group'):
            d = pair[group]
            require(0<=d['mutual']<=d['distinct']<=d['unique']<=d['above']<=d['queries'],
                    'Pair counts')
            for name in ('source','candidate','shift_only','reverse'):
                for kind,n in [('all_unique',d['unique']),('mutual',d['mutual'])]:
                    row = d[name][kind]
                    require(row['total']==n and row['missing']==0 and 0<=row['le5']<=n,'Distance totals')
            if group=='same_group':
                require(all(d[name]==d['source'] for name in ('candidate','shift_only','reverse')),
                        'Rigid movement distorted internal geometry')


def run(app,root):
    base = read(a.OUT)
    a.verify(base)
    require(base['app_source']==a.hashes(app,a.APP_FILES),'Map changed')
    with np.load(root/'ddp-kisa.npz',allow_pickle=False) as data:
        src, codes, level, db = (data[k] for k in ('source_xz','code','level','db'))
        cases, fit = platform_cases(app,shapes(app,'ddp')[-2][0],src,codes)
        a.match(cases['candidate'],data['xz'])
        a.match(level,np.array([a.floor_guess(c) for c in codes]))
    require(base['stations']['ddp']['fit']==fit,'Fit changed')
    variants = dict(source=src, **cases)
    doc = dict(source=a.hashes(a.HERE,['contrast.py','geometry.py','audit.py','aggregate.json']),
               areas={c:evaluate(db,codes,level,c,variants) for c in ('AB01','AB02')},
               binding_allowed=False)
    verify(doc)
    if OUT.exists():
        require(doc==read(OUT),'Contrast aggregate changed')
    else:
        with OUT.open('x',encoding='utf8',newline='\n') as stream:
            json.dump(doc,stream,allow_nan=False,indent=2)
            stream.write('\n')
    for name,item in doc['areas'].items():
        for group,d in item.items():
            print(name,group,d['queries'],d['above'],d['unique'],d['mutual'],d['distinct'],
                  {mode:[(d[mode][key]['le5'],d[mode][key]['p50']) for key in ('all_unique','mutual')]
                   for mode in variants})


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    p = argparse.ArgumentParser()
    p.add_argument('--app',type=Path,default=a.HERE.parents[1]/'station-guide')
    p.add_argument('--cache',type=Path,default=Path(os.getenv('LOCALAPPDATA',''))/'Jihagil/station-radio-71420')
    cfg = p.parse_args()
    with threadpool_limits(limits=1):
        run(cfg.app,cfg.cache)
