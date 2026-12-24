"""Store out-of-building estimates locally for the matched-prior experiment."""
from collections import Counter
import json
import numpy as np
from threadpoolctl import threadpool_limits
from . import grids,fit,model as m,SITES,LOCAL,HERE,digest,check,stamp,save,read


def version():
    return fit.version()|grids.version('dev')|stamp('stream.py fit.json weights.json dev.json')


def generate():
    src=version()
    stats,blocks=fit.collect()
    doc=read('fit')
    check(doc['sites']==stats,'Training count')
    folder=LOCAL/'points'
    folder.mkdir(parents=True,exist_ok=True)
    check(not folder.is_symlink() and not folder.resolve().is_relative_to(HERE.parent),'Cache location')
    index={}
    totals={}
    for split in ('train','dev'):
        last=None
        c=Counter()
        for site,i,w in grids.walks(split):
            if site!=last:
                if split=='train':
                    net=fit.fit(blocks,site)
                    check(fit.curve(net,blocks[site],stats[site]['eligible'])==doc['folds'][site],
                          'Excluded-site estimates changed')
                elif last is None:
                    net=fit.fit(blocks,None)
                    check(fit.serialize(net,'risk')==read('weights')['model'],'Fit changed')
                last=site
                print(split,site,c['walks'],flush=True)
            def score(x):
                return net.predict_proba(x)[:,1]
            z,q=m.project(w,score)
            if i==0:
                n=len(w['t'])//2
                pre={k:a[:(n+1)//2 if k in ('z','q') else n] for k,a in w.items()}
                prefix=m.project(pre,score)
                for a,b in zip((z,q),prefix,strict=True):
                    np.testing.assert_allclose(a[:n],b,atol=1.e-10,rtol=0.)
                c.update(cuts=1)
            f=folder/f'{split}-{site}-{i}.npz'
            result=dict(t=w['t'],v=w['v'],floor=w['floor'],point=z,confidence=q)
            if f.exists():
                with np.load(f,allow_pickle=False) as data:
                    check(set(data.files)==set(result),'Keys')
                    for key,a in result.items():
                        np.testing.assert_array_equal(data[key],a)
            else:
                with f.open('xb') as out:
                    np.savez_compressed(out,**result)
            index[f.name]=digest(f)
            c.update(walks=1,ticks=len(q),strong=int((q>=doc['threshold']).sum()))
        totals[split]=c
    path=folder/'index.json'
    if path.exists():
        check(json.loads(path.read_text('utf8'))==index,'Changed streams')
    else:
        with path.open('x',encoding='utf8',newline='\n') as out:
            json.dump(index,out,sort_keys=True)
    check(len(index)==374 and version()==src,'Incomplete streams')
    save('stream',dict(source=src,index=digest(path),totals=totals))
    print(totals,flush=True)


def walks(split):
    check(split in ('train','dev'),'Split')
    doc=read('stream')
    path=LOCAL/'points'/'index.json'
    check(doc['source']==version() and doc['index']==digest(path),'Stream index')
    index=json.loads(path.read_text('utf8'))
    stats=read(split)['sites']
    for site in SITES:
        for i in range(stats[site]['walks']):
            f=path.parent/f'{split}-{site}-{i}.npz'
            check(index[f.name]==digest(f),'Changed stream')
            with np.load(f,allow_pickle=False) as d:
                yield site,i,dict(d)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        generate()
