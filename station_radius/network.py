"""Fit a compact per-site posterior, optimizing the probability of a local hit."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax
from . import SEED


def distances(a,b):
    if any(x.ndim!=2 or x.shape[1]!=3 or not np.isfinite(x).all() for x in (a,b)):
        raise ValueError('Expected finite local coordinates')
    d=cdist(a[:,1:],b[:,1:])
    d[a[:,0,None]!=b[None,:,0]]=np.inf
    return d


def basis(points):
    # Training lattice only. Keep region in every key even when local xy are identical.
    cells=np.column_stack((points[:,0],np.floor(points[:,1:]/3.)))
    _,ids=np.unique(cells,axis=0,return_inverse=True)
    ids=ids.ravel()
    centres=np.array([points[ids==k].mean(0) for k in range(ids.max()+1)])
    d=distances(points,centres)
    target=softmax(-.5*(d/1.7)**2,axis=1)
    # Score every surveyed training location by the expected mass in its 5m disk.
    tight=np.exp(-.5*(d/2.8)**2)
    kernel=.65*(d<=5.)+.35*tight
    return dict(centres=centres,points=points,kernel=kernel.astype('f')),target.astype('f')


def decode(net,p):
    mass=p@net['kernel'].T
    chosen=mass.argmax(1)
    # A bounded local centroid breaks lattice ties without averaging across zones.
    result=net['points'][chosen].copy()
    for k in np.unique(chosen):
        take=chosen==k
        w=p[take]*net['kernel'][k]**3
        value=w.sum(1)
        if (value<=0).any():
            raise ValueError('Empty region mass')
        result[take,1:]=w@net['centres'][:,1:]/value[:,None]
    return result


def transform(x):
    # Strength in dB above -104. All transforms are per row, no normalization from other dates.
    power=x[:,:-1]
    y=(power-7.).clip(0,65)
    scale=np.sqrt(np.sum(y*y,axis=1,keepdims=True)).clip(30.)
    m=x[:,-1:]
    mag=np.log1p(m)/4.
    return np.column_stack((.62*y/24.+.38*6.*y/scale,
                            mag, np.tanh((m-50.)/24.),(m>0).astype('f'))).astype('f')


def forward(a,params):
    h=(a@params['A']+params['b']).clip(0.)
    g=(h@params['B']+params['c']).clip(0.)
    return h,g,softmax(g@params['C']+params['d'],axis=1)


def gradient(x,target,p):
    h,g,prob=forward(x,p)
    dc=(prob-target)/len(x)
    db=(dc@p['C'].T)*(g>0)
    da=(db@p['B'].T)*(h>0)
    return dict(A=x.T@da,b=da.sum(0),B=h.T@db,c=db.sum(0),C=g.T@dc,d=dc.sum(0))


def train(x,target,ids,epochs,augment):
    if len(ids)!=len(x) or not np.isfinite(x).all() or len(x)==0:
        raise ValueError('Bad training inputs')
    rng=np.random.default_rng(SEED)
    d=x.shape[1]+2
    def w(i,j):
        return (rng.standard_normal((i,j),dtype=np.float32)*np.float32(np.sqrt(2./i)))
    params=dict(A=w(d,128),b=np.zeros(128,'f'),B=w(128,80),c=np.zeros(80,'f'),
                C=w(80,target.shape[1]),d=np.zeros(target.shape[1],'f'))
    moment,energy=({k:np.zeros_like(v) for k,v in params.items()} for _ in range(2))
    step=0
    for epoch in range(1,max(epochs)+1):
        perm=rng.permutation(len(x))
        for j in range(0,len(x),512):
            batch=perm[j:j+512]
            a=x[batch]
            if augment:
                # Mimic gain offsets, measurement noise and missed transmitters during fit only.
                r=a[:,:-1]
                keep=(r>0)&(rng.random(r.shape,dtype=np.float32)>.12)
                noise=3.*rng.standard_normal((len(r),1),dtype=np.float32)
                r[:]=keep*(r+noise+1.5*rng.standard_normal(r.shape,dtype=np.float32)).clip(0.)
                a[:,-1]*=rng.random(len(a))>.18
            grad=gradient(transform(a),target[ids[batch]],params)
            step+=1
            rate=.003 if epoch<=7 else .0012
            alpha=rate*np.sqrt(1.-.999**step)/(1.-.9**step)
            for k,p in params.items():
                m,v=moment[k],energy[k]
                g=grad[k]
                m*=.9
                m+=.1*g
                v*=.999
                v+=.001*g*g
                p-=np.float32(alpha)*m/(np.sqrt(v)+1.e-8)
        if epoch in epochs:
            yield epoch,{k:v.copy() for k,v in params.items()}


def predict(net,x,mask):
    out=np.full((len(x),3),np.nan)
    for j in range(0,len(x),1024):
        ix=np.flatnonzero(mask[j:j+1024])+j
        if len(ix):
            _,_,p=forward(transform(x[ix]),net)
            out[ix]=decode(net,p)
    return out
