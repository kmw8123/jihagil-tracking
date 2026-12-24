"""Freeze unlabeled baseline and motion streams for comparing geometric corrections."""
import json
import numpy as np
from threadpoolctl import threadpool_limits
from route_evidence import motion,bank
from local_radio17 import study
from . import HERE,LOCAL,read,stamp,save,digest,check

site=study.site


def version():
    return stamp('PLAN.md __init__.py cache.py ../route_evidence/bank.py ../route_evidence/motion.py '
        '../route_evidence/motion.json ../local_radio17/study.py ../local_radio17/model.py '
        '../local_radio17/aggregate.json ../temporal_vote/landing.py ../temporal_vote/landing-freeze.json '
        '../route_transfer/site17.py')


def lock(name,files):
    path=LOCAL/(name+'.json')
    if path.exists():
        check(json.loads(path.read_text('utf8'))==files,'Files different')
    else:
        path.write_text(json.dumps(files,sort_keys=True),'utf8')
    return digest(path)


def rows(name='inputs'):
    path=LOCAL/(name+'.json')
    check(name in ('inputs','views') and digest(path)==read(name)['index'],'Private index drift')
    files=json.loads(path.read_text('utf8'))
    check(len(files)==9,'Incomplete evaluation')
    for s in site.SITES:
        for i,_ in enumerate(site.codes(s,'validation')):
            f=LOCAL/f'{name}-{s}-{i}.npz'
            check(digest(f)==files[f.name],'Record drift')
            with np.load(f,allow_pickle=False) as data:
                yield s,i,dict(data)


def main():
    src=version()
    LOCAL.mkdir(parents=True,exist_ok=True)
    check(not LOCAL.is_symlink() and not LOCAL.resolve().is_relative_to(HERE.parent),'Local only')
    models,_,index=study.train()
    items,_=study.prepare(models,index)
    files={}
    ticks=0
    for s,i,d,a in items:
        b,q=a['protected'],a['fused']
        w=site.load(s,site.codes(s,'validation')[i],index)
        check(not {'mark','POSI','z'}&set(w),'Labeled replay')
        h=motion.follow(b,q,'heading')
        study.validate_display(b,h)
        n=len(b)//2
        np.testing.assert_array_equal(h[:n],motion.follow(b[:n],q[:n],'heading'))
        np.testing.assert_array_equal(w['t'],d['t'])
        file=LOCAL/f'inputs-{s}-{i}.npz'
        files[file.name]=bank.store(file,dict(t=d['t'],origin=d['origin'],base=h,v=w['v'],
                                             gyro=w['gyro'],fused=q,protected=b))
        ticks+=len(h)
    check(ticks==14739 and len(files)==9 and src==version(),'Unexpected coverage')
    save('inputs',dict(source=src,walks=len(files),ticks=ticks,index=lock('inputs',files)))
    print('Unlabeled motion screens',len(files),ticks,flush=True)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
