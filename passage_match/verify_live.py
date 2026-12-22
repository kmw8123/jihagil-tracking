"""Compare reference batch and online search, including 0.5s controller and level transitions."""
from concurrent.futures import ProcessPoolExecutor
from route_lattice.predict import samples,weights
from route_lattice.joint import floor_bank
from stable_level.evidence import evidence_rows
from .predict import weights as index
from .join import HERE,ROOT,verify,checksum,cache,load,jobs,MODES
from .online import Tracker
from .selection import final_file
import numpy as np


def check(job,mode):
    d=load(cache(job,mode))
    atlas,net=weights(job[0])
    survey,match=index(job[0],'dense')
    eligible=job[0]=='2022' and mode=='full' and not bool(d['pressure'])
    steps=min(300,len(d['t']))
    sig=samples(job,d['t'][:steps],d['start'][0],atlas,mode)
    if eligible:aux=evidence_rows(job,d)
    player=Tracker(t0=d['start'][0],start=d['ref'].item(),pressure=bool(d['pressure']),
        points=d['pts'],atlas=atlas,net=net,survey=survey,match=match,
        transitions=floor_bank(job[0])[0] if eligible else None)
    paths=[];goals=[]
    for j,t in enumerate(d['t'][:steps]):
        vertical=None
        if eligible:
            vertical=d['v'][j],aux['valid'][j],aux['pending'][j],aux['motion'][j],aux['mass'][j]
        view=player.step(t=t,prior=d['prior'][j],v=d['active'][j],base=d['z'][j],p=d['p'][j],
                    take=d['take'][j],radio=d['radio'][j],packet=sig['packet'][j],
                    field=sig['field'][j],mag=sig['mag'][j],vertical=vertical)
        paths.append(view)
        goals.append(player.view.xy.screen.target)
    q=load(final_file(job,mode))
    baseline=q["screen"][:steps]
    delta=abs(np.array(goals)-q['target'][:steps])
    view=np.asarray(paths)
    diff=np.linalg.norm(view[:,:2]-baseline[:,:2],axis=1)
    np.testing.assert_array_equal(baseline[:,2],view[:,2])
    return np.array([steps,np.nanmax(diff),np.nanmax(delta),int((diff>.001).sum()),
                     int((delta>.001).sum()),int(eligible),int((np.diff(view[:,2])!=0.).sum())])


def one(job):
    return {m:check(job,m) for m in MODES}


def lock():
    return {k:checksum(ROOT/k) for k in ('passage_match/online.py','passage_match/verify_live.py','passage_match/replay_lock.json',
        'passage_match/selection.json','passage_match/selection_lock.json',
        'passage_match/join_lock.json','passage_match/joint.json','route_lattice/viewer.py',
        'route_lattice/live.py','stable_level/evidence.py')}


def main():
    verify(HERE/'online_lock.json',lock())
    cases=[j for j in jobs() if j[2]==0]
    if not any(j[0]=='2022' and not bool(load(cache(j,'full'))['pressure']) for j in cases):
        cases.append(next(j for j in jobs() if j[0]=='2022' and not bool(load(cache(j,'full'))['pressure'])))
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=list(pool.map(one,cases))
    report={}
    for m in MODES:
        n,d,g,over,moved,on,flips=np.stack([r[m] for r in rows]).T
        report[m]=dict(records=len(n),ticks=int(n.sum()),max_m=round(float(d.max()),8),
            max_goal_m=round(float(g.max()),8),over_mm=int(over.sum()),goal_over_mm=int(moved.sum()),
            floor_enabled=int(on.sum()),changes=int(flips.sum()))
        print(m,report[m],flush=True)
    if any(row['over_mm'] or row['goal_over_mm'] for row in report.values()):
        raise ValueError('Online disagreement')
    verify(HERE/'online.json',report)


if __name__=='__main__':
    main()
