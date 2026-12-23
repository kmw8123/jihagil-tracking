"""Portable regression trees for history_rank.estimator. No sklearn, pickle or private maps."""
from math import isfinite
from . import read

VARIANTS=('route','session','mixed')


def number(x):
    return type(x) in (float,int) and isfinite(x)


def validate(doc):
    if (doc['format']!=1 or doc['variant'] not in VARIANTS or doc['width']!=64
            or not number(doc['bias']) or len(doc['trees'])!=140):
        raise ValueError('Invalid tree bank')
    for tree in doc['trees']:
        if not 1<=len(tree)<=31:
            raise ValueError('Unexpected tree size')
        pending={0}
        used=set()
        while pending:
            j=pending.pop()
            used.add(j)
            x=tree[j]
            if number(x):
                continue
            if type(x) is not list or len(x)!=4:
                raise ValueError('Malformed node')
            k,t,left,right=x
            if type(k) is not int or not 0<=k<64 or not number(t):
                raise ValueError('Malformed split')
            for child in (left,right):
                if type(child) is not int or not j<child<len(tree) or child in used|pending:
                    raise ValueError('Invalid child')
                pending.add(child)
        if len(used)!=len(tree):
            raise ValueError('Unused node')


class Model:
    def __init__(self,doc):
        validate(doc)
        self.trees=doc['trees']
        self.bias=doc['bias']

    def one(self,row):
        # Input uses float32 as in estimator.evidence, comparisons use doubles.
        if len(row)!=64:
            raise ValueError('Expected 64 numerical inputs')
        v=list(map(float,row))
        if not all(map(isfinite,v)):
            raise ValueError('Nonfinite evidence')
        s=self.bias
        for tree in self.trees:
            node=tree[0]
            while isinstance(node,list):
                k,t,left,right=node
                node=tree[left if v[k]<=t else right]
            s+=node
        return s

    def predict(self,rows):
        return [self.one(row) for row in rows]


def load(name):
    if name not in VARIANTS:
        raise ValueError('Unknown model')
    doc=read('weights-'+name)
    if doc['variant']!=name:
        raise ValueError('Incorrect file')
    return Model(doc)
