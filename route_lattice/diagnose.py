"""Recoverable misses, display limits and subgroup balance after all paths are fixed."""
from concurrent.futures import ProcessPoolExecutor
from collections import Counter
import numpy as np
from route_vote.audit import source,clock
from .validate import trial,output,cache,jobs,MODES,load,HERE,ROOT,checksum,verify
from .bank import proposals


def one(job):
    report={}
    for mode in MODES:
        d=load(cache(job,mode))
        q=load(output(job,mode))
        paths=load(trial(job,mode))
        target=proposals(d,q)
        with np.load(source(job),allow_pickle=False) as f:y=f['POSI']
        i,true=clock(d,y)
        ok=paths['prior'][i,2]==y[1:,3]
        change=y[1:,3]!=y[:-1,3]
        close=(abs(q['z'][i]-true[:,None])<=5.)&(q['w'][i]>0.)
        mass=(close*q['w'][i]).sum(1)
        screen={k:abs(a[i,0]+1j*a[i,1]-true)<=5. for k,a in paths.items()}
        goals={k:abs((d['z'] if k=='prior' else target[k])[i]-true)<=5. for k in paths}
        miss=ok&~screen['prior']
        raw=miss&~goals['prior']
        displacement=paths['prior'][:,0]+1j*paths['prior'][:,1]
        cum=np.cumsum(d['active'])
        prev=(i-4).clip(0)
        gap=abs(displacement[i]-displacement[prev]-(cum[i]-cum[prev]))
        groups=dict(all=np.ones(len(i),bool),floor_change=change,wrong_floor=~ok,wrong_xy=miss,
                    missed_target=raw,display_late=miss&goals['prior'],interior_motion=gap>2.,
                    hand=np.full(len(i),job[0] in ('2018','2019')),strong_vote=target['conf'][i]>.70)
        result={}
        for k,m in groups.items():
            cond=m&ok
            info=dict(count=m.sum(),level=cond.sum(),available=(cond&close.any(1)).sum(),
                      majority=(cond&(mass>.5)).sum(),backup=(cond&d['take'][i]).sum())
            for name in goals:
                info[name+'_screen']=(cond&screen[name]).sum()
                info[name+'_target']=(cond&goals[name]).sum()
            result[k]=Counter({a:int(v) for a,v in info.items()})
        report[mode]=result
    return report


def lock():
    return {k:checksum(ROOT/k) for k in ('route_lattice/diagnose.py','route_lattice/validation.json',
                                        'route_lattice/validation_lock.json','route_vote/audit.py')}


if __name__=='__main__':
    verify(HERE/'diagnosis_lock.json',lock())
    with ProcessPoolExecutor(max_workers=2) as pool:rows=list(pool.map(one,jobs()))
    out={}
    for mode in MODES:
        out[mode]={}
        for key in rows[0][mode]:
            c=Counter()
            for r in rows:c.update(r[mode][key])
            out[mode][key]=dict(c)
        print(mode,out[mode]['wrong_xy'],flush=True)
    verify(HERE/'diagnosis.json',out)
