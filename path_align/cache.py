"""Replay directed survey matches using other training walks, never query marks."""
from collections import Counter
from itertools import chain
from threadpoolctl import threadpool_limits
import numpy as np
import json,sys,time
from radio_gate import training as tr,prepare as dev
from . import aligned as m,HERE,LOCAL,SITES,KINDS,MODES,stamp,read,save,check,digest


def version(mode,training):
    prior=tr.version(mode) if training else dev.version()
    key=('train-' if training else 'inputs-')+mode
    return stamp('PLAN.md __init__.py aligned.py cache.py ../radio_gate/'+key+'.json '+
                 '../sequence_match/samples.py ../survey_mix/survey.py')|{'../radio_gate/'+k:v for k,v in prior.items()}


def build(mode,training):
    check(mode in (KINDS if training else MODES),'Unknown condition')
    src=version(mode,training)
    key=('train-' if training else 'dev-')+mode
    folder=LOCAL/key
    folder.mkdir(exist_ok=True,parents=True)
    check(not folder.is_symlink() and not folder.resolve().is_relative_to(HERE.parent),'Use local cache')
    files=tr.p.ready()
    recorded=tr.ready(mode) if training else None
    sources={} if training else {(s,i):q for s,i,q in dev.walks(mode)}
    idx={}
    counts={}
    clock=time.perf_counter()
    for s in SITES:
        train=tr.p.train(s,files)
        rows=[m.routes(w) for w in train]
        if training:
            folds=list(tr.sv.folds([w['mark'] for w in train]))
            # radio_gate stream keys count queries in fold order, not file order.
            order=list(chain.from_iterable(test for _,_,test in folds))
            check(sorted(order)==list(range(len(train))),'Query permutation')
            queries=dict(zip(order,tr.streams(mode,s,recorded),strict=True))
        else:
            queries=[sources[s,i] for i in range(dev.schedules.infer.rec.N[s])]
            folds=[(0,range(len(train)),range(len(queries)))]
        seen=set()
        total=Counter()
        for _,ref,test in folds:
            check(not seen.intersection(test) and (not training or set(ref).isdisjoint(test)),'Overlap')
            survey=m.Atlas(list(chain.from_iterable(rows[j] for j in ref)))
            total.update(folds=1)
            for i in test:
                seen.add(i)
                w=queries[i]
                raw=train[i] if training else tr.p.load((s,'validation',i),files)
                check(training or not {'mark','POSI','z','truth'}&set(raw),'Evaluation marker in input')
                np.testing.assert_array_equal(w['t'],raw['t'])
                if training:
                    np.testing.assert_array_equal(w['v'],raw['v'])
                    np.testing.assert_array_equal(w['marks'],raw['mark'][1:])
                    np.testing.assert_array_equal(w['truth'],raw['z'][1:])
                args=(w['t'],w['v'],w['base'],raw['mag'],raw['valid'])
                candidates,info=m.replay(survey,*args)
                if (not training) or i==test[0]:
                    cut=len(candidates)//2
                    early=m.replay(survey,*(x[:cut] for x in args))
                    for small,large in zip(early,(candidates,info),strict=True):
                        np.testing.assert_array_equal(small,large[:cut])
                    total.update(cuts=1)
                check(np.isfinite(info).all(),'Invalid metadata')
                values=dict(t=w['t'],v=w['v'],pulse=w['pulse'],base=w['base'],p=candidates,info=info)
                if training:
                    values.update(marks=w['marks'],truth=w['truth'])
                else:
                    values.update(origin=w['origin'])
                name,sha=tr.write(folder,s,i,**values)
                idx[name]=sha
                live=np.isfinite(candidates)
                total.update(walks=1,ticks=len(candidates),fresh=int(live[:,0].sum()),
                             tracked=int(live[:,1].sum()),long=int((info[:,1,2]>=5.).sum()),
                             advanced=int((info[:,1,2]>0.).sum()))
            print(key,s,len(seen),round(time.perf_counter()-clock,2),flush=True)
        check(seen==set(range(len(queries))),'Lost trace')
        counts[s]=total
    total=sum(counts.values(),Counter())
    check((total['walks'],total['ticks'],total['cuts'])==((311,139021,20) if training else (63,56533,63)),
          'Missing evaluation')
    check(version(mode,training)==src and files==tr.p.ready() and (not training or tr.ready(mode)==recorded),
          'Unstable inputs')
    manifest=folder/'manifest.json'
    if manifest.exists():
        check(json.loads(manifest.read_text('utf8'))==idx,'Changed cache')
    else:
        with manifest.open('x',encoding='utf8',newline='\n') as out:
            json.dump(idx,out,sort_keys=True)
    save(key,dict(source=src,mode=mode,training=training,sites=counts,total=total,index=digest(manifest)))
    print(key,dict(total),flush=True)


def walks(mode,training=False):
    check(mode in (KINDS if training else MODES),'Unknown condition')
    key=('train-' if training else 'dev-')+mode
    result=read(key)
    folder=LOCAL/key
    p=folder/'manifest.json'
    check(result['source']==version(mode,training) and result['index']==digest(p),'Wrong input')
    files=json.loads(p.read_text('utf8'))
    for s in SITES:
        for i in range(result['sites'][s]['walks']):
            f=folder/(s+'-'+str(i)+'.npz')
            check(files[f.name]==digest(f),'Changed prediction')
            with np.load(f,allow_pickle=False) as data:
                yield s,i,dict(data)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        check(sys.argv[1] in ('train','dev'),'Expected train or dev')
        build(sys.argv[2],sys.argv[1]=='train')
