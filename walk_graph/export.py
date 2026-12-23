"""Release only decision thresholds and per-leaf probabilities, never the source observations."""
import numpy as np
from threadpoolctl import threadpool_limits
from . import portable as p,train as t,stamp,digest,check,save


def pack(model):
    check(model.n_features_in_==p.WIDTH and len(model.estimators_)==p.TREES,'Model mismatch')
    roots=[]
    pieces=[]
    n=0
    for tree in model.estimators_:
        node=tree.tree_
        roots.append(n)
        ix=np.arange(node.node_count)+n
        leaf=node.children_left==-1
        outputs=np.zeros((len(ix),2))
        outputs[leaf]=node.value[leaf,:,0]
        pieces.append(dict(left=np.where(leaf,ix,node.children_left+n).astype('<i4'),
                           right=np.where(leaf,ix,node.children_right+n).astype('<i4'),
                           feature=np.where(leaf,-1,node.feature).astype('<i2'),
                           threshold=np.where(leaf,0.,node.threshold).astype('<f8'),
                           outputs=outputs.astype('<f8')))
        n+=node.node_count
    return dict(roots=np.array(roots,dtype='<i4'))|{k:np.concatenate([a[k] for a in pieces]) for k in pieces[0]}


def version():
    return stamp('export.py portable.py quality.py model-phone.json model-research.json train.py')


def main():
    src=version()
    weights={}
    for mode in ('phone','research'):
        model=t.models(mode)['drawing']
        packed=pack(model)
        forest=p.Forest(packed)
        x=np.random.default_rng(71438).normal(size=(512,p.WIDTH))
        np.testing.assert_allclose(forest.predict(x),model.predict(x),rtol=0.,atol=1.e-12)
        f=p.path(mode)
        with f.open('xb') as out:
            np.savez_compressed(out,**packed)
        weights[mode]=dict(sha256=digest(f),bytes=f.stat().st_size,trees=p.TREES,features=p.WIDTH,
                           nodes=len(packed['feature']),leaves=int((packed['feature']==-1).sum()))
        print(mode,weights[mode],flush=True)
    check(src==version(),'Training provenance changed')
    save('release',dict(source=src,weights=weights))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
