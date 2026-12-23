"""Supervise the network on trusted training spans only, excluding validation views."""
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from sequence_match import samples
from signal_sequence import history as h, prepare as p
from station_radius import network
from uah_trial.verify import check,digest
from . import LOCAL, MODES, SITES, read, save, source

EPOCHS=24


def provenance():
    return source('PLAN.md __init__.py learn.py ../station_radius/network.py '
                  '../sequence_match/samples.py ../signal_sequence/history.py '
                  '../signal_sequence/prepare.py ../slot_signal/extract.py')


def features(w,v,levels,keys,mode):
    n=len(w['t'])
    if (mode not in MODES or not n or len(v)!=n or len(levels)!=n or
            not np.isfinite(v).all() or np.isinf(levels).any() or
            not np.allclose(np.diff(w['t']),.5,rtol=0.,atol=1.e-6)):
        raise ValueError('Invalid sample stream')
    ticks=np.arange(n)
    q=h.shape(w,v,levels,ticks)
    # L2-normalized descriptors in a distance frame; no reference coordinates.
    d=q['disp']
    parts=[q['direction']*3.,q['ab']*3.,q['variation']*4.,q['seen']*.28,
           np.c_[d.real,d.imag]/20.,np.c_[v.real,v.imag]*1.5]
    if mode=='research':
        begin=np.maximum.accumulate(np.where(np.r_[True,np.diff(levels)!=0],ticks,0))
        lag=ticks[:,None]-np.array([0,10,20])
        for raw in h.streams(w,'full',keys):
            for j in range(3):
                x=raw[lag[:,j].clip(0)]*(lag[:,j,None]>=begin[:,None])
                parts.append(h.unit(np.maximum(x-5.,0.)**1.4)*(4.-j))
    x=np.column_stack(parts).astype('f')
    if not np.isfinite(x).all():
        raise ValueError('Nonfinite feature')
    return x


def assemble(rows,keys,mode):
    pts=[]
    x=[]
    for w in rows:
        ref=samples.anchors(w)
        # A missing level interrupts the lagged history. Never fill it from a future marker.
        keep=ref['ok']&(ref['error']<=2.)&np.isfinite(w['f'])
        if not np.any(keep):
            continue
        x.append(features(w,w['v'],w['f'],keys,mode)[keep])
        z=ref['z'][keep]
        pts.append(np.c_[ref['floor'][keep],z.real,z.imag])
    loc=np.vstack(pts)
    loc[:,1:]=1.5*np.round(loc[:,1:]/1.5)
    points,labels=np.unique(loc,axis=0,return_inverse=True)
    grid,y=network.basis(points)
    return np.vstack(x),labels.ravel(),grid,y,len(x)


def fit(x,y,labels):
    rng=np.random.default_rng(71427)
    def weights(i,j):
        return rng.standard_normal((i,j),dtype=np.float32)*np.float32(np.sqrt(2./i))
    params=dict(A=weights(x.shape[1],160),b=np.zeros(160,'f'),B=weights(160,128),c=np.zeros(128,'f'),
                C=weights(128,y.shape[1]),d=np.zeros(y.shape[1],'f'))
    m,v=({k:np.zeros_like(p) for k,p in params.items()} for _ in range(2))
    step=0
    for epoch in range(EPOCHS):
        perm=rng.permutation(len(x))
        for j in range(0,len(x),256):
            ids=perm[j:j+256]
            a=x[ids]
            a*= (rng.random(a.shape,dtype=np.float32)>.10)/.9
            grad=network.gradient(a,y[labels[ids]],params)
            step+=1
            rate=.003 if epoch<16 else .001
            alpha=np.float32(rate*np.sqrt(1.-.999**step)/(1.-.9**step))
            for key,p0 in params.items():
                g=grad[key]
                m[key]*=.9
                m[key]+=.1*g
                v[key]*=.999
                v[key]+=.001*g*g
                p0-=alpha*m[key]/(np.sqrt(v[key])+1.e-8)
    if not all(np.isfinite(a).all() for a in params.values()):
        raise ValueError('Diverged')
    return params


def path(site,mode):
    if site not in SITES or mode not in MODES:
        raise ValueError('Unexpected partition')
    return LOCAL/(site+'-'+mode+'.npz')


def main(mode):
    src=provenance()
    inputs=p.ready()
    runs={}
    LOCAL.mkdir(parents=True,exist_ok=True)
    for site in SITES:
        dst=path(site,mode)
        if dst.exists():
            raise FileExistsError('Training already saved')
        rows=p.train(site,inputs)
        keys=h.channels(rows) if mode=='research' else ([],[])
        x,labels,grid,y,used=assemble(rows,keys,mode)
        params=fit(x,y,labels)
        check(src==provenance(),'Source changed')
        with dst.open('xb') as f:
            np.savez_compressed(f,**grid,**params)
        runs[site]=dict(records=len(rows),used=used,frames=len(x),features=x.shape[1],
                        points=len(y),classes=y.shape[1],weights=digest(dst))
        print(mode,site,len(x),y.shape,flush=True)
    check(sum(v['records'] for v in runs.values())==311 and inputs==p.ready(),'Training scope changed')
    save('fit-'+mode,dict(source=src,mode=mode,epochs=EPOCHS,sites=runs))


def load(site,mode):
    report=read('fit-'+mode)
    check(report['source']==provenance() and report['mode']==mode and
          digest(path(site,mode))==report['sites'][site]['weights'],'Different training')
    with np.load(path(site,mode),allow_pickle=False) as f:
        return dict(f)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
