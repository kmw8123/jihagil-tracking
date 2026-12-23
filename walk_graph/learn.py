"""Fit transition counts exclusively on training walks. Locations stay local."""
from collections import Counter
import numpy as np
from sequence_match import samples
from radius_trail import folds
from route_transfer import site17
from . import LOCAL,SITES,EXTRA,read,save,stamp,digest,check

CELL=1.5


def version():
    return stamp('PLAN.md __init__.py learn.py ../sequence_match/samples.py '
                 '../route_transfer/site17.py ../signal_sequence/prepare.py '
                 '../motion_radius/learn.py ../moving_grid/external.json ../motion_radius/fit-phone.json')


def rows_for(s,sig):
    return site17.training(s,sig) if s in EXTRA else folds.p.train(s,sig)


def encode(w):
    n=len(w['t'])
    if (not n or w['t'].shape!=(n,) or w['v'].shape!=(n,) or w['f'].shape!=(n,)
            or w['mark'].ndim!=2 or w['mark'].shape[1]<4 or len(w['mark'])<2
            or w['z'].shape!=(len(w['mark']),) or not np.isfinite(w['mark']).all()
            or not np.isfinite(w['t']).all() or not np.isfinite(w['v']).all()
            or np.isinf(w['f']).any() or not np.isfinite(w['z']).all()
            or not np.allclose(np.diff(w['t']),.5,rtol=0.,atol=1.e-6)):
        raise ValueError('Bad training clock')
    r=samples.anchors(w)
    good=r['ok']&(r['error']<=2.)&np.isfinite(w['f'])
    idx=np.flatnonzero(good)
    z=r['z'][good]
    loc=np.c_[r['floor'][good],np.round(z.real/CELL)*CELL,np.round(z.imag/CELL)*CELL]
    # Only connect consecutive validated training samples, also checking the unrounded step.
    edge=(np.diff(idx)==1)&(np.diff(loc[:,0])==0)&(abs(np.diff(z))<=2.)
    return loc,edge


def fit(walks):
    runs=[encode(w) for w in walks]
    loc,ids=np.unique(np.vstack([r[0] for r in runs]),axis=0,return_inverse=True)
    if not len(loc) or not np.isfinite(loc).all():
        raise ValueError('Empty or invalid survey')
    ids=ids.ravel()
    i=0
    counts=Counter()
    seen=np.zeros(len(loc),np.int64)
    for coords,valid in runs:
        seq=ids[i:i+len(coords)]
        seen[np.unique(seq)]+=1
        i+=len(coords)
        pairs=np.sort(np.c_[seq[:-1],seq[1:]][valid],axis=1)
        counts.update({(int(a),int(b)) for a,b in pairs if a!=b})
    link=np.array(sorted(counts),dtype=np.int64).reshape(-1,2)
    weight=np.array([counts[tuple(x)] for x in link],np.int64)
    check(i==len(ids) and (seen>=1).all() and
          (loc[link[:,0],0]==loc[link[:,1],0]).all(),'Invalid links')
    return dict(points=loc,seen=seen,links=link,count=weight),i


def path(s):
    check(s in SITES+EXTRA,'Unknown building')
    return LOCAL/(s+'.npz')


def load(s):
    doc=read('fit')
    check(doc['source']==version() and doc['sites'][s]['weights']==digest(path(s)),'Graph changed')
    with np.load(path(s),allow_pickle=False) as f:
        return dict(f)


def main():
    sig=version()
    inputs=folds.p.ready(),site17.ready()
    LOCAL.mkdir(exist_ok=False)
    sites={}
    for s in SITES+EXTRA:
        walks=rows_for(s,inputs[int(s in EXTRA)])
        net,n=fit(walks)
        with path(s).open('xb') as f:
            np.savez_compressed(f,**net)
        stats=dict(walks=len(walks),frames=n,cells=len(net['points']),links=len(net['links']),
                   repeated=int((net['count']>=2).sum()),weights=digest(path(s)))
        print(s,stats['walks'],n,stats['cells'],stats['links'],stats['repeated'],flush=True)
        sites[s]=stats
    check(sum(sites[s]['walks'] for s in SITES)==311 and sum(sites[s]['walks'] for s in EXTRA)==25
          and sum(sites[s]['frames'] for s in SITES)==80896 and sig==version()
          and inputs==(folds.p.ready(),site17.ready()),'Changed training survey')
    save('fit',dict(sites=sites,source=sig))


if __name__=='__main__':
    main()
