"""Causal step-by-step integration check without reading reference markers."""
import numpy as np
from stable_level.evidence import evidence_rows
from route_lattice.predict import samples,weights
from route_lattice.joint import floor_bank
from .validate import (jobs,MODES,HERE,ROOT,load,cache,output,mix,corrected,verify,checksum)
from .live import view
from .screen import display
from .gentle import display as gentle,OPTIONS


def compare(job,mode,policy):
    if job not in jobs() or mode not in MODES:raise ValueError('Development only')
    atlas,net=weights(job[0])
    d=load(cache(job,mode))
    q=load(output(job,mode))
    n=min(240,len(d['t']))
    z=mix(d,q)['ramp']
    expected=(gentle if policy in OPTIONS else display)(d,q,z,policy)
    enabled=job[0]=='2022' and mode=='full' and not bool(d['pressure'])
    if enabled:
        expected=corrected(job,d,expected)
        aux=evidence_rows(job,d)
    signals=samples(job,d['t'][:n],d['start'][0],atlas,mode)
    engine=view(t0=d['start'][0],start=d['ref'].item(),pressure=bool(d['pressure']),policy=policy,
                points=d['pts'],atlas=atlas,net=net,transitions=floor_bank(job[0])[0] if enabled else None)
    actual=[]
    for j,t in enumerate(d['t'][:n]):
        vertical=None
        if enabled:
            vertical=(d['v'][j],aux['valid'][j],aux['pending'][j],aux['motion'][j],aux['mass'][j])
        actual.append(engine.step(t=t,prior=d['prior'][j],v=d['active'][j],base=d['z'][j],p=d['p'][j],
                    take=d['take'][j],radio=d['radio'][j],packet=signals['packet'][j],
                    field=signals['field'][j],mag=signals['mag'][j],vertical=vertical))
    actual=np.asarray(actual)
    np.testing.assert_array_equal(expected[:n,2],actual[:,2])
    np.testing.assert_allclose(expected[:n],actual,atol=.001,rtol=0.)
    return n,float(np.nanmax(abs(expected[:n]-actual))),int(enabled)


def main():
    files=('motion_display/screen.py','motion_display/live.py','motion_display/sample.py',
           'motion_display/gentle.py','motion_display/second.json',
           'motion_display/validation.json','route_lattice/viewer.py','route_lattice/playback.json')
    verify(HERE/'sample_lock.json',{k:checksum(ROOT/k) for k in files})
    report={}
    cases=[j for j in jobs() if j[2]==0]
    if not any(j[0]=='2022' and not bool(load(cache(j,'full'))['pressure']) for j in cases):
        cases.append(next(j for j in jobs() if j[0]=='2022' and not bool(load(cache(j,'full'))['pressure'])))
    for mode in MODES:
        n,e,on=zip(*(compare(job,mode,'along') for job in cases))
        report[mode]=dict(records=len(n),ticks=sum(n),max_m=round(max(e),8),floor_enabled=sum(on))
        print(mode,report[mode],flush=True)
    verify(HERE/'sample.json',report)


if __name__=='__main__':main()
