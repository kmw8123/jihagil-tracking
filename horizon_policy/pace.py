"""Recreate the previously defined pace folds and keep numeric trees off Git."""
from pathlib import Path
import os
from io import BytesIO
import hashlib
import numpy as np
from graph_walker import data,freeze
from pace_transfer import model as mixed
from map_filter.evaluate import stamp,read,save,require

HERE=Path(__file__).resolve().parent
DIR=Path(os.environ.get("LOCALAPPDATA",Path.home()/".cache"))/"Jihagil"/"horizon-pace-01"
REFERENCE=HERE.parent/'corridor_consensus'/'rank-lock.json'


class NumericPace:
    """Preorder representation, one feature row per sensor tick."""
    def __init__(self,arrays):
        self.trees=arrays
        require(len(arrays)==96,'Tree count')

    def predict(self,x):
        x=np.asarray(x,dtype=np.float32)
        require(x.ndim==2 and x.shape[1]==24 and np.isfinite(x).all(),'Pace features')
        total=np.zeros(len(x))
        rows=np.arange(len(x))
        for a in self.trees:
            j=np.zeros(len(x),dtype=np.int64)
            for _ in range(9):
                p=a[j]
                k=p[:,2].astype(np.int64)
                active=k>=0
                if not active.any():
                    break
                nxt=np.where(x[rows,np.maximum(0,k)]<=p[:,3],p[:,0],p[:,1])
                j[active]=nxt[active].astype(np.int64)
            require(np.all(a[j,2]<0),'Unfinished tree')
            total+=a[j,4]
        return total/len(self.trees)


def location(i):
    require(type(i)==int and 0<=i<=5,'Fold')
    return DIR/('pace-'+str(i)+'.npz')


def load(i):
    manifest=read(HERE/'pace-lock.json')
    require(manifest['source']==stamp(HERE/'pace.py') and manifest['prior']==stamp(REFERENCE),'Pace version')
    raw=location(i).read_bytes()
    require(hashlib.sha256(raw).hexdigest()==manifest['packs'][i]['sha'],'Pace bytes')
    with np.load(BytesIO(raw),allow_pickle=False) as z:
        return NumericPace([z['arr_'+str(j)] for j in range(96)])


def run():
    fit=read(REFERENCE)['fit']
    rows=list(mixed.graph_rows())
    groups=[i for i,_,_ in data.load_development()]
    optical=mixed.stack(mixed.optical_rows())
    require(len(rows)==len(groups)==42,'Train records')
    DIR.mkdir(parents=True,exist_ok=True)
    packs=[]
    for i in range(6):
        sub=[r for r,k in zip(rows,groups,strict=True) if k!=i]
        m=mixed.fit((mixed.stack(sub),optical))
        prev=fit['pace'] if i==5 else fit['folds'][i]['pace']
        require(freeze.digest(m)==prev,'Changed training data')
        trees=[np.column_stack((t.children_left,t.children_right,t.feature,t.threshold,t.value[:,0,0]))
               for t in (a.tree_ for a in m.estimators_)]
        where=location(i)
        if not where.exists():
            with where.open('xb') as f:
                np.savez_compressed(f,*trees)
        with np.load(where,allow_pickle=False) as z:
            for j,x in enumerate(trees):
                np.testing.assert_array_equal(x,z['arr_'+str(j)])
        x=np.concatenate([r[0] for r in rows])
        np.testing.assert_array_equal(NumericPace(trees).predict(x),m.predict(x))
        packs.append(dict(sha=hashlib.sha256(where.read_bytes()).hexdigest(),forest=prev,
                          trainingWalks=len(sub),parityFrames=len(x)))
        print('verified fold',i,len(sub),len(x),flush=True)
    save(HERE/'pace-lock.json',dict(source=stamp(HERE/'pace.py'),prior=stamp(REFERENCE),packs=packs))


if __name__=='__main__':
    run()
