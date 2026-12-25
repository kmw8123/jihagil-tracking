"""Causal pace training on independently weighted sources. No holdout access."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from graph_walker.dev import previous
from graph_walker.data import load_development
from graph_walker.pace import prepare
from graph_walker.freeze import frozen
from pace_sources.wu import batches


def graph_rows():
    for _,obs,y in load_development():
        t,x,_,ok,_=prepare(obs)
        j=previous(y.time,t)
        take=ok&(j>=0)&(j+1<len(y.time))
        v=np.linalg.norm(np.diff(y.points,axis=0),axis=1)/np.diff(y.time)
        speed=v[j[take]]
        use=np.isfinite(speed)&(speed>0)&(speed<3.)
        if np.any(use):
            yield x[take][use],speed[use],np.ones(use.sum())/use.sum()


def optical_rows():
    for b in batches("train"):
        use=b.ok&np.isfinite(b.y)&(b.y>=0)&(b.y<3.)&(b.weight>0)
        if not use.any():
            raise ValueError("empty optical session")
        yield b.x[use],b.y[use],b.weight[use]*b.weight.sum()/b.weight[use].sum()


def stack(rows):
    x,y,w=(np.concatenate(arrays) for arrays in zip(*rows))
    assert x.shape==(len(y),24) and np.isfinite(x).all() and np.all(w>0)
    return x,y,w/w.sum()


def fit(inputs):
    x,y,w=(np.concatenate(a) for a in zip(*inputs))
    model=ExtraTreesRegressor(n_estimators=96,min_samples_leaf=24,max_depth=9,
                             random_state=20261225,n_jobs=1)
    return model.fit(x,y,sample_weight=w/len(inputs))


def candidates():
    graph=stack(graph_rows())
    optical=stack(optical_rows())
    return dict(original=frozen(),joint=fit((graph,optical)),optical=fit((optical,)))
