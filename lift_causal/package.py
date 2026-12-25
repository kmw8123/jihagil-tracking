"""Offline export only. Neither raw readings nor IDs are part of the model."""
import struct
from hashlib import sha256
import numpy as np
from threadpoolctl import threadpool_limits
from carry_pressure import export
from lift_inertial import review, run
from lift_inertial.signals import prep, require
from .clock import HERE, pressure_model, PORTABLE

META=HERE/'resources.json'


def pack(learner):
    require(learner.n_features_in_==27 and len(learner.estimators_)==160 and
            list(learner.classes_)==[0,1],'Model shape')
    trees=[item.tree_ for item in learner.estimators_]
    starts=np.cumsum([0]+[tree.node_count for tree in trees])
    n=int(starts[-1])
    require(160<n<2**24,'Unexpected model size')
    codes=np.zeros(n,'<u4')
    data=np.zeros(n,'<f8')
    for root,tree in zip(starts[:-1],trees,strict=True):
        indices=np.where(tree.children_left>=0)[0]
        leaves=np.where(tree.children_left<0)[0]
        require(np.all(tree.children_left[indices]==indices+1) and np.all(tree.feature[indices]>=0)
                and np.all(tree.feature[indices]<27),'Model layout')
        codes[root+indices]=(tree.feature[indices]<<24)|(root+tree.children_right[indices])
        data[root+indices]=tree.threshold[indices]
        codes[root+leaves]=27<<24
        data[root+leaves]=tree.value[leaves,0,1]
    return b''.join([struct.pack('<4I',0x314C474A,160,n,27),starts.astype('<u4').tobytes(),
                     codes.tobytes(),data.tobytes()])


def private(name):
    base=prep.CACHE.resolve()
    require(base!=HERE.parent and HERE.parent not in base.parents,'Private folder')
    require(name in ('lift-causal-v1.bin','lift-pressure-v1.bin'),'Unknown file')
    return base/name


def put(name,raw):
    path=private(name)
    if path.exists():
        require(path.read_bytes()==raw,'File mismatch')
    else:
        with path.open('xb') as f:
            f.write(raw)
    return dict(name=name,bytes=len(raw),sha256=sha256(raw).hexdigest())


def build():
    with threadpool_limits(limits=1):
        learner,train=run.fit()
        pressure,_=export.package(pressure_model())
        require(sha256(pressure).hexdigest()==PORTABLE['package']['sha256'],'Pressure package')
        result=dict(plan=review.stamp(HERE/'PORT_PLAN.md'),source=review.stamp(HERE/'package.py'),
                    original=train['model']['weights'],inertial=put('lift-causal-v1.bin',pack(learner)),
                    pressure=put('lift-pressure-v1.bin',pressure))
        run.save(META,result)
        return result


if __name__=='__main__':
    print(build())
