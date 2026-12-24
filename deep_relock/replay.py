"""Seal the four causal views before joining with development marks."""
import json
import numpy as np
from threadpoolctl import threadpool_limits
from turn_register import cache,pace
from local_radio17.model import inputs
from . import model,LOCAL,HERE,stamp,read,check,digest,save


def version():
    return stamp('PLAN.md __init__.py replay.py model.py ../turn_register/pace-scores.json '
                 '../turn_register/pace.json ../turn_register/pace.py ../turn_register/cache.py '
                 '../local_radio17/model.py ../route_transfer/site17.py ../route_evidence/motion.py '
                 '../survey_reverse/train.py ../sequence_match/samples.py ../signal_sequence/history.py')


def run():
    src=version()
    LOCAL.mkdir(parents=True,exist_ok=True)
    check(not LOCAL.is_symlink() and not LOCAL.resolve().is_relative_to(HERE.parent),'Private folder')
    idx=cache.site.ready()
    saved={}
    groups={}
    total=0
    for s,i,d,views in pace.frozen():
        if s not in groups:
            rows=cache.site.training(s,idx)
            groups[s]=model.train(rows)
            total+=len(rows)
        w=cache.site.load(s,cache.site.codes(s,'validation')[i],idx)
        np.testing.assert_array_equal(d['t'],w['t'])
        b=views['inertial']
        n=len(b)//2
        out=model.predict(inputs(w,len(b)),b,groups[s])
        part=model.predict(inputs(w,n),b[:n],groups[s])
        for k in model.ARMS:
            cache.study.validate_display(b,out[k])
            np.testing.assert_allclose(part[k],out[k][:n],atol=1.e-6,rtol=0.,equal_nan=True)
        path=LOCAL/f'view-{s}-{i}.npz'
        saved[path.name]=cache.bank.store(path,dict(t=d['t'],origin=d['origin'],**out))
        print('checked',len(saved),len(b),flush=True)
    check(len(saved)==9 and total==25 and src==version(),'Incomplete')
    f=LOCAL/'index.json'
    if not f.exists():
        f.write_text(json.dumps(saved,sort_keys=True),'utf8')
    check(json.loads(f.read_text('utf8'))==saved,'Drift')
    save('freeze',dict(source=src,index=digest(f),walks=len(saved),cuts=len(saved),train=total))


def frozen():
    f=LOCAL/'index.json'
    doc=read('freeze')
    check(digest(f)==doc['index'] and doc['source']==version(),'Stale model')
    saved=json.loads(f.read_text('utf8'))
    for s,i,d,views in pace.frozen():
        path=LOCAL/f'view-{s}-{i}.npz'
        check(digest(path)==saved[path.name],'Stale view')
        with np.load(path,allow_pickle=False) as r:
            np.testing.assert_array_equal(d['t'],r['t'])
            np.testing.assert_array_equal(views['inertial'],r['previous'])
            yield s,i,dict(t=r['t'],origin=r['origin'],base=r['previous'],gyro=d['gyro']),{
                k:r[k] for k in model.ARMS}


if __name__=='__main__':
    with threadpool_limits(limits=1):
        run()
