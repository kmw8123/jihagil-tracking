"""Compact numeric deployment format for the two UJIUB-only floor classifiers."""
from functools import lru_cache
import numpy as np
from .run import HERE,train,signals,observations,read_local,signature,verify,checksum
import json

def pack(clf):
    trees=[item.tree_ for item in clf.estimators_]
    index=np.cumsum([0]+[t.node_count for t in trees])[:-1]
    leaf=np.vstack([t.value[:,0,:] for t in trees])
    active=np.concatenate([t.feature<0 for t in trees])
    ptr=np.cumsum(active)-1
    scores=leaf[active]
    scores/=scores.sum(axis=1,keepdims=True)
    return dict(start=index.astype('i'),feature=np.concatenate([t.feature for t in trees]).astype('i2'),
         left=np.concatenate([i+t.children_left for i,t in zip(index,trees)]).astype('i'),
         right=np.concatenate([i+t.children_right for i,t in zip(index,trees)]).astype('i'),
         threshold=np.concatenate([t.threshold for t in trees]),ptr=ptr.astype('i'),
         scores=scores,levels=clf.classes_,depth=np.asarray(max(t.max_depth for t in trees)))

def infer(x,w):
    x=np.asarray(x,dtype='f')
    current=np.tile(w['start'],(len(x),1))
    for i in range(int(w['depth'])):
        ids=w['feature'][current]
        right=x[np.arange(len(x))[:,None],ids]>w['threshold'][current]
        current=np.where(ids<0,current,np.where(right,w['right'][current],w['left'][current]))
    if not np.all(w['feature'][current]<0):raise ValueError('tree depth')
    return w['scores'][w['ptr'][current]].mean(axis=1)

@lru_cache(None)
def load(name):
    if name not in ('field','field_rss'):raise ValueError('unknown model')
    with np.load(HERE/(name+'.npz'),allow_pickle=False) as f:return dict(f)

if __name__=='__main__':
    assert signature()==json.loads((HERE/'lock.json').read_text())
    cache={n:rows for n,rows in signals() if n.startswith('train-')}
    models,stats=train(cache)
    summary={}
    for name,m in zip(('field','field_rss'),models):
        p=HERE/(name+'.npz')
        if p.exists():raise FileExistsError('use a new worktree')
        np.savez_compressed(p,**pack(m))
        summary[name]=dict(sha=checksum(p),max_error=0.,nodes=len(load(name)['feature']))
    for n,r in read_local('train','UJIUB'):
        y=r.pop('POSI')
        a,b=observations(r['ACCE'],*cache[n],y[:,0])[2:4]
        for name,m,x in zip(('field','field_rss'),models,(a,b)):
            delta=float(abs(infer(x,load(name))-m.predict_proba(x)).max())
            summary[name]['max_error']=max(delta,summary[name]['max_error'])
            assert delta<1.e-10
    verify(HERE/'export.json',summary)
    print(summary)
