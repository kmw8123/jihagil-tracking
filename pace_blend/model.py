"""Constrained stacking with person- and session-grouped cross fitting."""
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from zipfile import ZipFile
from pace_sources.wu import _selected,wu
from pace_transfer.model import graph_rows,optical_rows,stack,fit


def folds():
    with ZipFile(wu.ARCHIVE) as z:
        people=[r[2] for r in _selected(z,"train")]
    groups=list(dict.fromkeys(people))
    assert len(groups)==8 and len(people)==73
    return np.arange(42)%4,np.array([groups.index(x)%4 for x in people])


def block(rows,mask):
    assert len(rows)==len(mask) and mask.any()
    return stack([r for r,b in zip(rows,mask) if b])


def join(x,orig,both):
    a=orig.predict(x)
    b=both.predict(x)
    return np.column_stack((x,a,b,a-b))


def target(z,y,w):
    delta=z[:,-1]
    # Well-defined even at coincident expert predictions.
    return (y-z[:,-2])*delta/(delta**2+1e-5),w*(delta**2+1e-5)


def calibrate():
    fg,fo=folds()
    g,o=list(graph_rows()),list(optical_rows())
    shards=[]
    for k in range(4):
        gt,ot=block(g,fg!=k),block(o,fo!=k)
        orig=fit([gt])
        both=fit([gt,ot])
        for batch,f in ((g,fg),(o,fo)):
            x,y,w=block(batch,f==k)
            z=join(x,orig,both)
            ratio,weight=target(z,y,w)
            raw=sum(batch[i][2].sum() for i in np.where(f==k)[0])
            shards.append((z,ratio,weight*(raw/sum(r[2].sum() for r in batch))))
    x,y,w=(np.concatenate(v) for v in zip(*shards))
    assert x.shape[1]==27 and np.isfinite(x).all() and np.isfinite(y).all() and (w>0).all()
    return ExtraTreesRegressor(n_estimators=64,min_samples_leaf=64,max_depth=6,
        random_state=20261226,n_jobs=1).fit(x,y,sample_weight=w)


class Blend:
    def __init__(self,original,joint,gate):
        self.original,self.joint,self.gate=original,joint,gate

    def predict(self,x):
        z=join(x,self.original,self.joint)
        alpha=np.clip(self.gate.predict(z),0.,1.)
        return z[:,-2]+alpha*z[:,-1]
