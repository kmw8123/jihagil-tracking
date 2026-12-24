"""Vectorized numerical tree replay, checked against the portable evaluator."""
import numpy as np
from future_risk import trees
from . import check


def compile_bank(doc):
    from sklearn.ensemble._hist_gradient_boosting.predictor import TreePredictor
    from sklearn.ensemble._hist_gradient_boosting.common import PREDICTOR_RECORD_DTYPE
    check(doc['format']==1 and doc['variant']=='coast' and doc['width']==86 and len(doc['trees'])==80,
          'Unexpected model')
    blank=np.empty((0,8),np.uint32)
    idx=np.zeros(doc['width'],np.uint32)
    models=[]
    for tree in doc['trees']:
        nodes=np.zeros(len(tree),PREDICTOR_RECORD_DTYPE)
        check(0<len(tree)<=19,'Bad tree size')
        found={0}
        for j,x in enumerate(tree):
            check(j in found,'Orphan node')
            if trees.finite(x):
                nodes[j]['value']=x
                nodes[j]['is_leaf']=1
            else:
                k,t,l,r=x
                check(type(k) is int and 0<=k<86 and trees.finite(t),'Invalid input')
                for child in (l,r):
                    check(type(child) is int and j<child<len(tree) and child not in found,'Bad graph')
                    found.add(child)
                nodes[j]['feature_idx']=k
                nodes[j]['num_threshold']=t
                nodes[j]['left']=l
                nodes[j]['right']=r
        models.append(TreePredictor(nodes,blank,blank))
    def predict(x):
        check(x.ndim==2 and x.shape[1]==86 and np.isfinite(x).all(),'Expected 86 finite features')
        x=np.require(x,dtype=np.float64,requirements=['C','W'])
        value=np.full(len(x),doc['bias'],float)
        for tree in models:
            value+=tree.predict(x,blank,idx,n_threads=1)
        return value
    probe=np.random.default_rng(714240).normal(1.,8.,(256,86)).astype('f4')
    np.testing.assert_allclose(predict(probe),trees.predict(doc,probe),rtol=0.,atol=1.e-12)
    return predict
