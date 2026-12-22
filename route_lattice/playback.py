"""Compare streaming candidate to batched traces including every pressure-free transition."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from stable_level.evidence import evidence_rows
from .joint import floor_bank
from .viewer import PathView
from .predict import samples,weights
from .validate import jobs,cache,trial,MODES,HERE,ROOT,load,verify,checksum


def one(job):
    atlas,net=weights(job[0])
    runs={}
    for mode in MODES:
        d=load(cache(job,mode))
        eligible=job[0]=='2022' and not bool(d['pressure']) and mode=='full'
        if job[2]!=0 and not eligible:continue
        count=len(d['t']) if eligible else min(240,len(d['t']))
        fields=samples(job,d['t'][:count],d['start'][0],atlas,mode)
        m=PathView(t0=d['start'][0],start=d['ref'].item(),pressure=bool(d['pressure']),
              points=d['pts'],atlas=atlas,net=net,policy='ramp',
              transitions=floor_bank(job[0])[0] if eligible else None)
        if eligible:r=evidence_rows(job,d)
        path=[]
        for j,t in enumerate(d['t'][:count]):
            aux=None
            if eligible:aux=(d['v'][j],r['valid'][j],r['pending'][j],r['motion'][j],r['mass'][j])
            path.append(m.step(t=t,prior=d['prior'][j],v=d['active'][j],base=d['z'][j],
                p=d['p'][j],take=d['take'][j],radio=d['radio'][j],packet=fields['packet'][j],
                field=fields['field'][j],mag=fields['mag'][j],vertical=aux))
        screen=load(trial(job,mode,'final'))
        ref=screen['ramp_floor' if mode=='full' else 'ramp'][:count]
        path=np.stack(path)
        np.testing.assert_array_equal(path[:,2],ref[:,2],err_msg=str((job,mode)))
        np.testing.assert_allclose(path,ref,rtol=0.,atol=.001,err_msg=str((job,mode)))
        runs[mode]=count,float(np.nanmax(abs(path-ref))),int(eligible),int((ref[:,2]!=screen['ramp'][:count,2]).sum())
    return runs


def lock():
    return {k:checksum(ROOT/k) for k in ('route_lattice/viewer.py','route_lattice/playback.py',
          'route_lattice/level.py','route_lattice/joint.json','route_lattice/joint_lock.json',
          'route_lattice/stream_lock.json','route_lattice/stream.json','stable_level/evidence.py')}


if __name__=='__main__':
    verify(HERE/'playback_lock.json',lock())
    cases=[j for j in jobs() if j[2]==0 or (j[0]=='2022' and not bool(load(cache(j,'full'))['pressure']))]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(one,cases))
    report={}
    for mode in MODES:
        t,e,k,c=zip(*(v[mode] for v in rows if mode in v))
        report[mode]=dict(walks=len(t),ticks=sum(t),max_m=round(max(e),8),
                           enabled=sum(k),changed=sum(c))
    print(report)
    verify(HERE/'playback.json',report)
