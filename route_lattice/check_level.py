"""Compare every updated display floor after each fixed horizontal trajectory."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from level_evidence.continuity.evidence import observe
from landing_context.validate import train
from .level import DisplayFloor
from .validate import trial,load,cache,jobs,HERE,ROOT,checksum,verify


def replay(job):
    d=load(cache(job,'full'))
    if job[0]!='2022' or bool(d['pressure']):raise ValueError('Incorrect profile')
    b=train(job[0])[0]
    views=load(trial(job,'full','final'))
    checks={}
    for key in ('near','ramp','fade','strong'):
        screen=views[key]
        m=DisplayFloor(b)
        r=observe(job,d,screen)
        args=zip(screen,d['v'],r['valid'],r['pending'],r['motion'],r['wifi'],r['local'],
                 r['mag'],r['mass'],strict=True)
        z=np.asarray([m.step(*a) for a in args])
        np.testing.assert_array_equal(z,views[key+'_floor'][:,2])
        checks[key]=int((z!=screen[:,2]).sum())
    return len(screen),checks


def lock():
    return {k:checksum(ROOT/k) for k in ('route_lattice/joint.json','route_lattice/joint_lock.json',
        'route_lattice/level.py','route_lattice/check_level.py','level_evidence/continuity/evidence.py')}


if __name__=='__main__':
    verify(HERE/'level_lock.json',lock())
    selected=[j for j in jobs() if j[0]=='2022' and not bool(load(cache(j,'full'))['pressure'])]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(replay,selected))
    result=dict(records=len(rows),ticks=sum(n for n,_ in rows),
         edits={k:sum(r[k] for _,r in rows) for k in rows[0][1]})
    print(result)
    verify(HERE/'level.json',result)
