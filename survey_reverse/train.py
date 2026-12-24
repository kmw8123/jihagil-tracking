"""Fit the same local neural survey with optional mirrored training histories."""
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from walk_graph import predict as graph
from motion_radius import learn
from . import HERE,LOCAL,check,stamp,digest,save,read

MODES=('external','research')


def version():
    return stamp('PLAN.md __init__.py train.py ../walk_graph/predict.py ../walk_graph/learn.py '
         '../motion_radius/learn.py ../motion_radius/fit-research.json ../moving_grid/external.json '
         '../station_radius/network.py ../sequence_match/samples.py ../signal_sequence/history.py '
         '../signal_sequence/prepare.py ../route_transfer/site17.py')


def reverse(w):
    t=w['t']
    check('mark' in w and 'z' in w and 'f' in w and len(t)>1 and
          np.allclose(np.diff(t),.5,rtol=0.,atol=1.e-6),'Training rows only')
    k=t.searchsorted(w['time'])
    take=np.flatnonzero((k<len(t))&(w['time']>t[0]-.5))[::-1]
    # Move each original packet to the reversed training tick, retaining its measured age.
    r={key:w[key][take] for key in ('source','age','db','kind')}
    r.update(t=t,time=t[len(t)-1-k[take]])
    r.update({key:w[key][::-1] for key in ('mag','valid','f')})
    # First sample is the new origin. A step from j to j-1 is the negative of v[j].
    r['v']=np.r_[0j,-w['v'][:0:-1]]
    return r


def mirror(rows,keys):
    batches=[]
    for w in rows:
        ref=learn.samples.anchors(w)
        keep=ref['ok']&(ref['error']<=2.)&np.isfinite(w['f'])
        if not np.any(keep):
            continue
        r=reverse(w)
        x=learn.features(r,r['v'],r['f'],keys,'research')
        batches.append(x[::-1][keep])
    return np.vstack(batches)


def train(x,rev,y,labels,seed=714372):
    check(x.shape==rev.shape and len(x)==len(labels) and np.isfinite(rev).all(),'Training shapes')
    rng=np.random.default_rng(71427)
    direction=np.random.default_rng(seed)
    def weights(i,j):
        return rng.standard_normal((i,j),dtype=np.float32)*np.float32(np.sqrt(2./i))
    params=dict(A=weights(x.shape[1],160),b=np.zeros(160,'f'),B=weights(160,128),c=np.zeros(128,'f'),
                C=weights(128,y.shape[1]),d=np.zeros(y.shape[1],'f'))
    m,v=({k:np.zeros_like(p) for k,p in params.items()} for _ in range(2))
    step=0
    flipped=0
    for epoch in range(learn.EPOCHS):
        perm=rng.permutation(len(x))
        for j in range(0,len(x),256):
            ids=perm[j:j+256]
            a=x[ids]
            use=direction.random(len(ids))<.5
            flipped+=int(use.sum())
            a[use]=rev[ids[use]]
            a*=(rng.random(a.shape,dtype=np.float32)>.10)/.9
            grad=learn.network.gradient(a,y[labels[ids]],params)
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
    check(all(np.isfinite(a).all() for a in params.values()),'Diverged')
    return params,flipped


def file(s):
    check(s in (*graph.SITES,*graph.EXTRA),'Invalid training network')
    return LOCAL/(s+'.npz')


def main(mode):
    check(mode in MODES,'Split')
    src=version()
    LOCAL.mkdir(parents=True,exist_ok=True)
    check(not LOCAL.is_symlink() and not LOCAL.is_relative_to(HERE.parent),'Private training outputs')
    sig=graph.inputs(mode)[0]
    stats={}
    for s in graph.sites(mode):
        rows=graph.learn.rows_for(s,sig)
        keys=learn.h.channels(rows)
        x,labels,grid,y,n=learn.assemble(rows,keys,'research')
        previous=graph.network(s,mode)
        for k in ('points','centres'):
            np.testing.assert_array_equal(previous[k],grid[k])
        rev=mirror(rows,keys)
        new,flipped=train(x,rev,y,labels)
        f=file(s)
        out=grid|new
        if f.exists():
            with np.load(f,allow_pickle=False) as a:
                for k in out:
                    np.testing.assert_array_equal(out[k],a[k])
        else:
            np.savez_compressed(f,**out)
        stats[s]=dict(walks=len(rows),used=n,samples=len(x),width=x.shape[1],flipped=flipped,
             epochs=learn.EPOCHS,classes=y.shape[1],weights=digest(f))
        print(s,len(rows),n,len(x),x.shape[1],flipped,flush=True)
    check(src==version(),'Training code changed')
    save('fit-'+mode,dict(source=src,sites=stats))


def load(s,mode):
    a=read('fit-'+mode)
    path=file(s)
    check(a['source']==version() and a['sites'][s]['weights']==digest(path),'Weights changed')
    with np.load(path,allow_pickle=False) as f:
        return dict(f)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main(sys.argv[1])
