"""Numerical tree bank. Team members only need NumPy to make predictions."""
import math
from . import HERE,check,digest,read

WIDTH={'risk':127,'gain':192}


def finite(v):
    return type(v) in (int,float) and math.isfinite(v)


def validate(item):
    check(set(item)=={'risk','gain','cutoff'} and finite(item['cutoff'])
          and 0.<item['cutoff']<1.,'Bad warning cutoff')
    for name,width in WIDTH.items():
        m=item[name]
        check(set(m)=={'variant','width','format','bias','trees'} and m['format']==1
              and m['variant']==name and m['width']==width and finite(m['bias'])
              and len(m['trees'])==72,'Malformed ensemble')
        for tree in m['trees']:
            check(1<=len(tree)<=17,'Unexpected node count')
            seen={0}
            for j,node in enumerate(tree):
                check(j in seen,'Unused node')
                if finite(node):
                    continue
                check(type(node) is list and len(node)==4,'Bad node')
                k,t,left,right=node
                check(type(k) is int and 0<=k<width and finite(t),'Invalid split')
                for i in (left,right):
                    check(type(i) is int and j<i<len(tree) and i not in seen,'Invalid child')
                    seen.add(i)


def load(mode):
    check(mode in ('research','phone'),'Unsupported model')
    key='weights-'+mode
    check(digest(HERE/(key+'.json'))==read('training-'+mode)['weights'],'Weights changed')
    raw=read(key)
    check(set(raw)=={'4','8'},'Unexpected horizon')
    for item in raw.values():
        validate(item)
    return {int(k):v for k,v in raw.items()}


def predict(m,x):
    import numpy as np
    check(x.ndim==2 and x.shape[1]==m['width'] and np.isfinite(x).all(),'Invalid features')
    # One vectorized traversal per batch. Compare float32 features against double splits.
    values=np.asarray(x,dtype=np.float64)
    result=np.full(len(values),m['bias'],dtype=float)
    for tree in m['trees']:
        leaves=np.array([finite(node) for node in tree])
        idx=np.zeros(len(values),dtype=int)
        rows=np.arange(len(values))
        fields=np.array([[0,node,i,i] if leaves[i] else node for i,node in enumerate(tree)])
        feature=fields[:,0].astype(int)
        child=fields[:,2:].astype(int)
        for depth in range(len(tree)):
            rows=rows[~leaves[idx[rows]]]
            if not len(rows):
                break
            j=idx[rows]
            higher=values[rows,feature[j]]>fields[j,1]
            idx[rows]=child[j,higher.astype(int)]
        result+=fields[idx,1]
    if m['variant']=='risk':
        return 1./(1.+np.exp(-np.clip(result,-500.,500.)))
    return result
