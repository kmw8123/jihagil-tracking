"""Read-only numerical ensemble. No pickle, route, cell, location or radio table."""
import numpy as np
from . import HERE,read,digest,check

WIDTH=120
TREES=112
DEPTH=16
KEYS={'roots','left','right','feature','threshold','outputs'}


class Forest:
    def __init__(self,a):
        if set(a)!=KEYS:
            raise ValueError('Unexpected model entries')
        roots=a['roots']
        left,right=a['left'],a['right']
        k,d,y=a['feature'],a['threshold'],a['outputs']
        n=len(k)
        if (any(v.dtype.kind not in 'iu' for v in (roots,left,right,k))
                or d.dtype.kind!='f' or y.dtype.kind!='f' or not TREES<=n<=200000
                or roots.shape!=(TREES,) or roots[0]!=0 or roots[-1]>=n or np.any(np.diff(roots)<=0)
                or any(v.shape!=(n,) for v in (left,right,k,d)) or y.shape!=(n,2)
                or not np.isfinite(d).all() or not np.isfinite(y).all()
                or np.any((y<0)|(y>1)) or np.any(y[:,0]>y[:,1])):
            raise ValueError('Invalid numerical ensemble')
        limit=np.repeat(np.r_[roots[1:],n],np.diff(np.r_[roots,n]))
        leaf=k==-1
        ids=np.arange(n)
        if (np.any((k<-1)|(k>=WIDTH)) or np.any(y[~leaf]!=0.) or np.any(d[leaf]!=0.) or
                any(np.any(np.where(leaf,child!=ids,(child<=ids)|(child>=limit))) for child in (left,right))
                or not np.array_equal(np.bincount(np.r_[roots,left[~leaf],right[~leaf]],minlength=n),np.ones(n))):
            raise ValueError('Invalid decision links or leaf')
        depth=np.zeros(n,int)
        for _ in range(DEPTH+1):
            depth=np.where(leaf,0,1+np.maximum(depth[left],depth[right]))
        if depth.max()>DEPTH:
            raise ValueError('Tree depth outside bound')
        self.roots=roots
        self.k=np.maximum(k,0)
        self.left,self.right=left,right
        self.d,self.y=d,y

    def predict(self,x):
        x=np.asarray(x,dtype=np.float32)
        if x.ndim!=2 or x.shape[1]!=WIDTH or not np.isfinite(x).all():
            raise ValueError('Expected a finite 120-column input')
        out=np.empty((len(x),2))
        for start in range(0,len(x),256):
            block=x[start:start+256]
            rows=np.arange(len(block))[:,None]
            ix=np.broadcast_to(self.roots,(len(block),TREES))
            for _ in range(DEPTH):
                test=block[rows,self.k[ix]]<=self.d[ix]
                ix=np.where(test,self.left[ix],self.right[ix])
            out[start:start+len(block)]=self.y[ix].mean(axis=1)
        return out


def path(mode):
    check(mode in ('phone','research'),'Unknown model')
    return HERE/('trust_'+mode+'.npz')


def load(mode):
    f=path(mode)
    record=read('release')['weights'][mode]
    check(f.stat().st_size==record['bytes'] and f.stat().st_size<=2500000
          and digest(f)==record['sha256'],'Weight file mismatch')
    with np.load(f,allow_pickle=False) as package:
        return Forest(dict(package))
