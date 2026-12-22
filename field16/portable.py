"""Numerical tree arrays for a local, pickle-free, single-frame scorer."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np


@dataclass
class Trees:
    offset: float
    width: int
    values: np.ndarray
    features: np.ndarray
    threshold: np.ndarray
    left: np.ndarray
    right: np.ndarray

    @classmethod
    def encode(cls,net):
        # Only one-output, numerical, finite-feature HGB regressors are used.
        trees = [p.nodes for p, in net._predictors]
        if any(t['is_categorical'].any() for t in trees):
            raise ValueError('Only numerical trees')
        n,m = len(trees),max(map(len,trees))
        def copy(name,dtype):
            out = np.zeros((n,m),dtype=dtype)
            for i,row in enumerate(trees):
                out[i,:len(row)] = row[name]
            return out
        return cls(float(net._baseline_prediction.item()),int(net.n_features_in_),
                   copy('value',float),copy('feature_idx',int),copy('num_threshold',float),
                   copy('left',int),copy('right',int))

    def write(self,path):
        np.savez_compressed(Path(path),**vars(self))

    @classmethod
    def read(cls,path):
        with np.load(path,allow_pickle=False) as raw:
            d = dict(raw)
        d['offset'] = float(d['offset'])
        d['width'] = int(d['width'])
        obj = cls(**d)
        if not np.isfinite(obj.offset) or obj.width<=0 or obj.values.ndim!=2 or not obj.values.size:
            raise ValueError('Missing tree data')
        for a in (obj.left,obj.right,obj.features,obj.threshold,obj.values):
            if a.shape!=obj.values.shape or not np.isfinite(a).all():
                raise ValueError('Inconsistent tree arrays')
        if (obj.features.min()<0 or obj.features.max()>=obj.width or
            any((u<0).any() or (u>=u.shape[1]).any() or
                ((u>0)&(u<=np.arange(u.shape[1]))).any() for u in (obj.left,obj.right))
            or not np.array_equal(obj.left==0,obj.right==0)):
            raise ValueError('Invalid tree index')
        return obj

    def predict(self,x):
        x = np.asarray(x,float)
        if x.ndim!=2 or x.shape[1]!=self.width or not np.isfinite(x).all():
            raise ValueError('Expected finite feature rows')
        # Internal addresses increase strictly, zero indicates leaf.
        rows = np.arange(len(x))[:,None]
        tree = np.arange(len(self.left))[None,:]
        pos = np.zeros((len(x),len(self.left)),int)
        for _ in range(self.left.shape[1]):
            a = self.left[tree,pos]
            if not a.any():
                break
            b = self.right[tree,pos]
            cond = x[rows,self.features[tree,pos]]<=self.threshold[tree,pos]
            pos = np.where(a==0,pos,np.where(cond,a,b))
        # Preserve sequential summation order and exact ties of leaf values.
        sums = np.c_[np.full(len(x),self.offset),self.values[tree,pos]]
        return sums.cumsum(axis=1)[:,-1]
