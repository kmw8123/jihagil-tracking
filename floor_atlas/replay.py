"""Query-excluded graph comparisons. Only the training split supplies a reference map."""
from collections import Counter
import json
import numpy as np
import sys
from threadpoolctl import threadpool_limits
from signal_match.score import seq,undirected
from . import sensors as s,graph as g,check,digest,read,stamp,save,LOCAL,SITES


def version():
    return s.version()|stamp('inputs.json graph.py replay.py ../signal_match/score.py')


def groups(rows,training):
    if not training:
        yield list(range(len(rows))),None
        return
    keys=[undirected(seq(w['mark'])) for w in rows]
    routes=list(dict.fromkeys(keys))
    n=min(len(routes),4)
    check(n>=2,'Insufficient distinct routes')
    for fold in range(n):
        held=set(routes[fold::n])
        ref=[i for i,k in enumerate(keys) if k not in held]
        query=[i for i,k in enumerate(keys) if k in held]
        check(ref and query and not {keys[i] for i in ref}&held,'Route overlap')
        yield ref,query


def infer(w,a,n):
    obs={k:w[k][:n] for k in g.FEATURES}
    obs.update(level=w['level'],begin=w['begin'])
    return g.summarize(obs,a)


def record(split):
    check(split in ('train','validation'),'Invalid split')
    training=split=='train'
    src=version()
    idx=s.ready()
    path=LOCAL/('states-'+split)
    path.mkdir(exist_ok=True)
    check(not path.is_symlink() and path.resolve().parent==LOCAL.resolve(),'Use local cache')
    files={}
    tally={}
    for site in SITES:
        train=s.load(site,'train',idx)
        rows=train if training else s.load(site,split,idx)
        levels=np.unique(np.concatenate([w['mark'][:,3] for w in train]))
        stats=Counter()
        seen=set()
        for ref,query in groups(train,training):
            if query is None:
                query=list(range(len(rows)))
            inventory=np.unique(np.concatenate([train[j]['mark'][:,3] for j in ref]))
            np.testing.assert_array_equal(inventory,levels)
            atlas=g.Atlas([train[j] for j in ref],inventory)
            for i in query:
                check(i not in seen,'Duplicate query')
                seen.add(i)
                w=rows[i]
                n=len(w['t'])
                u=infer(w,atlas,n)
                cut=not training or i==query[0]
                if cut:
                    early=infer(w,atlas,n//2)
                    for k,v in early.items():
                        np.testing.assert_allclose(v,u[k][:len(v)],rtol=0.,atol=1.e-9)
                u.update(levels=levels)
                f=path/f'{site}-{i}.npz'
                if f.exists():
                    with np.load(f,allow_pickle=False) as old:
                        check(set(old.files)==set(u),'Keys')
                        for k in u:
                            np.testing.assert_array_equal(old[k],u[k])
                else:
                    np.savez_compressed(f,**u)
                files[f.name]=digest(f)
                stats.update(walks=1,ticks=n,cuts=int(cut),steps=len(u['mass']))
            stats.update(folds=1)
            print(site,split,dict(stats),flush=True)
        check(seen==set(range(len(rows))),'Lost query')
        tally[site]=stats
    f=path/'manifest.json'
    if f.exists():
        check(json.loads(f.read_text('utf8'))==files,'Changed state')
    else:
        f.write_text(json.dumps(files,sort_keys=True),'utf8')
    check(src==version(),'Source changed')
    save(split,dict(source=src,sites=tally,total=sum(tally.values(),Counter()),index=digest(f)))


def walks(split):
    check(split in ('train','validation'),'Forbidden')
    path=LOCAL/('states-'+split)
    d=read(split)
    f=path/'manifest.json'
    check(d['source']==version() and digest(f)==d['index'],'Wrong predictions')
    files=json.loads(f.read_text('utf8'))
    idx=s.ready()
    for site in SITES:
        for i,w in enumerate(s.load(site,split,idx)):
            f=path/f'{site}-{i}.npz'
            check(files[f.name]==digest(f),'Modified replay')
            with np.load(f,allow_pickle=False) as data:
                yield site,i,w,dict(data)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        for split in sys.argv[1:]:
            record(split)
