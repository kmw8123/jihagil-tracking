"""Cache current display + candidate lattice. No test sources, no development markers."""
import json
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from yaw_anchor import motion,freeze,switch
from radio_gate import prepare as p
from moving_grid import after
from route_transfer import infer
from . import HERE,LOCAL,SITES,ALL,MODES,check,stamp,digest,read,save


def version():
    return stamp('PLAN.md __init__.py inputs.py ../yaw_anchor/motion.py ../yaw_anchor/motion.json '
        '../yaw_anchor/verify.py ../floor_atlas/conditional.py ../segment_motion/evaluation.py '
        '../radio_gate/prepare.py ../reception_path/replay.py ../route_transfer/inputs.json '
        '../route_transfer/infer.py ../moving_grid/after.py ../moving_grid/recover.py '
        '../moving_grid/external.json ../moving_grid/external.py')


def primary():
    check(motion.read('motion')['source']==motion.version(),'Stale incumbent')
    paths=freeze.all_paths()
    original,_=switch.prev.prepare()
    for key in MODES:
        for s,i,a,_,_,origin,_ in p.inputs(key):
            w,d=paths[s,i]
            t=w['t']
            times,ori,_,old=original[key][s,i]
            for x in (times,a['t']):
                np.testing.assert_allclose(x,t,atol=1.e-7,rtol=0.)
            np.testing.assert_allclose(origin,ori,atol=1.e-7,rtol=0.)
            base=old['location'].copy()
            z=base[:,0]+1j*base[:,1]
            on=switch.detect(s,i,t)
            q=d[switch.MAP[key]+'_joint']
            pos,_=motion.display(z[0],z,on,q,'brake')
            base[:,0]=pos.real
            base[:,1]=pos.imag
            yield key,s,i,dict(t=t,v=a['v'],base=base,z=a['z'],score=a['score'],
                               reference=a['s'][:,2],origin=ori,missing=on)


def additional():
    files=infer.frozen()
    for s,i,d in after.walks('external'):
        a=infer.get(s,i,'external',files)
        np.testing.assert_array_equal(a['t'],d['t'])
        np.testing.assert_allclose(a['origin'],d['origin'],rtol=0.,atol=1.e-7)
        np.testing.assert_allclose(a['v'],d['v'],rtol=0.,atol=1.e-6,equal_nan=True)
        base=after.recover.apply(d,d['peak'],d['power'])
        yield 'external',s,i,dict(t=a['t'],v=a['v'],base=base,z=a['z'],score=a['score'],
                    reference=a['s'][:,2],origin=a['origin'],missing=np.zeros(len(a['t']),bool))


def checkrow(d):
    check(set(d)=={'t','v','z','score','base','reference','origin','missing'},'Unexpected columns')
    n=len(d['v'])
    check(d['base'].shape==(n,3) and d['reference'].shape==d['missing'].shape==d['t'].shape==(n,)
          and d['z'].shape==d['score'].shape==((n+1)//2,8)
          and np.allclose(np.diff(d['t']),.5),'Grid dimensions')


def path(key,s,i):
    check(key in ALL and s in (*SITES,*after.ext.site.SITES) and type(i) is int and 0<=i<100,'Bad split')
    return LOCAL/f'{key}-{s}-{i}.npz'


def main():
    src=version()
    LOCAL.mkdir(exist_ok=True,parents=True)
    check(not LOCAL.is_symlink() and not LOCAL.is_relative_to(HERE.parent),'Unsafe cache')
    manifest={}
    stats={k:Counter() for k in ALL}
    for stream in (additional,primary):
        for key,s,i,d in stream():
            checkrow(d)
            f=path(key,s,i)
            check(f.name not in manifest,'Duplicate')
            if f.exists():
                with np.load(f,allow_pickle=False) as a:
                    for k,x in d.items():
                        np.testing.assert_array_equal(a[k],x)
            else:
                np.savez(f,**d)
            manifest[f.name]=digest(f)
            stats[key].update(walks=1,ticks=len(d['t']),absent=int(d['missing'].sum()),
                    invalid=int((~np.isfinite(d['base']).all(1)).sum()))
        print({k:dict(v) for k,v in stats.items() if v},flush=True)
    check(src==version(),'Source changed')
    f=LOCAL/'manifest.json'
    if f.exists():
        check(manifest==json.loads(f.read_text('utf8')),'Changed files')
    else:
        f.write_text(json.dumps(manifest,sort_keys=True),'utf8')
    save('inputs',dict(source=src,index=digest(f),stats=stats))


def ready():
    a=read('inputs')
    f=LOCAL/'manifest.json'
    check(a['source']==version() and digest(f)==a['index'],'Outdated data')
    return json.loads(f.read_text('utf8'))


def rows(mode,index):
    check(mode in ALL,'Unknown mode')
    for s in (after.ext.site.SITES if mode=='external' else SITES):
        n=len(after.ext.site.codes(s,'validation')) if mode=='external' else infer.rec.N[s]
        for i in range(n):
            f=path(mode,s,i)
            check(index[f.name]==digest(f),'Stale data')
            with np.load(f,allow_pickle=False) as a:
                d=dict(a)
            checkrow(d)
            yield s,i,d


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
