"""Portable sparse numerical inference, no pickled object graphs or device IDs."""
import numpy as np
from scipy.sparse import csr_matrix

DEPTH = 12


def pack(model):
    nodes = [m.tree_ for m in model.estimators_]
    start = np.cumsum([0]+[n.node_count for n in nodes[:-1]],dtype=np.int32)
    f = np.concatenate([n.feature for n in nodes]).astype('i2')
    threshold = np.concatenate([n.threshold for n in nodes])
    branch = [np.concatenate([getattr(n,side)+i for n,i in zip(nodes,start)]).astype('i4')
              for side in ('children_left','children_right')]
    votes = []
    for n in nodes:
        v = n.value[n.children_left<0,0]
        votes.append(v/v.sum(axis=1,keepdims=True))
    q = csr_matrix(np.vstack(votes))
    return dict(start=start,feature=f,threshold=threshold,left=branch[0],right=branch[1],
                votes=q.data,cls=q.indices.astype('i2'),rowptr=q.indptr,shape=np.array(q.shape),
                mask=np.array(model.n_features_in_))


def infer(w,x):
    if x.shape[1]!=int(w['mask']):raise ValueError('Wrong feature count')
    current = np.tile(w['start'],(len(x),1))
    x = x.astype('f4')
    for _ in range(DEPTH):
        f = w['feature'][current]
        bit = x[np.arange(len(x))[:,None],np.maximum(f,0)]>w['threshold'][current]
        current = np.where(f<0,current,np.where(bit,w['right'][current],w['left'][current]))
    leaf = w['feature']<0
    if not leaf[current].all():raise ValueError('Excess depth')
    j = (np.cumsum(leaf)-1)[current]
    leaves = csr_matrix((w['votes'],w['cls'],w['rowptr']),shape=tuple(w['shape']))
    sums = csr_matrix((np.full(j.size,1./j.shape[1]),j.ravel(),
                       np.arange(len(x)+1)*j.shape[1]),shape=(len(x),leaves.shape[0]))
    return (sums@leaves).toarray()
