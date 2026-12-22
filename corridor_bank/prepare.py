"""Rebuild the published 63 trajectories, retaining causal model output outside git only."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import numpy as np
from slot_signal.orbit_eval import inputs,alternatives
from slot_signal.validate import jobs,step,tracks,isolated,file,load,ROOT,verify,checksum,YEARS
from slot_signal.extract import OUT as RADIO

HERE=Path(__file__).resolve().parent
OUT=RADIO.parent/'corridor_bank01'


def local(job,tag='in'):
    if job not in jobs() or tag not in ('in','filtered','position','final','refine','posterior'):
        raise ValueError('Invalid cache key')
    if OUT.resolve().is_relative_to(ROOT.resolve()):raise ValueError('Private data outside repository only')
    return OUT/job[0]/f'{job[1]}-{job[2]:03}-{tag}.npz'


def save(f,**values):
    f.parent.mkdir(exist_ok=True,parents=True)
    if f.exists():
        check=load(f)
        if set(values)!=set(check):raise ValueError('Cache inputs changed')
        for k,v in values.items():np.testing.assert_array_equal(v,check[k])
    else:
        tmp=f.with_suffix('.work')
        with tmp.open('wb') as z:np.savez_compressed(z,**values)
        tmp.replace(f)


def one(job):
    d,q=step(job)
    pts,p,a,absent=inputs(job,d)
    base=isolated(q,pts,p)
    if absent.any():
        alternate,ok,v=alternatives(q['prior'],q['v'],pts,a)['turn']
        take=absent&ok
        active=np.where(take,v,q['v'])
        z=np.where(take,alternate,base)
    else:
        take=np.zeros(len(p),bool)
        active=q['v']
        z=base
    actual=tracks(dict(q,v=active),dict(prior=z))['prior']
    expected=load(file(job,'shift'))['turn']
    np.testing.assert_allclose(actual,expected,atol=1.e-6,rtol=0.)
    save(local(job),**d,active=active,delta=q['v'],z=z,pts=pts,p=p,take=take,out=actual)
    return dict(records=1,ticks=len(p),backup=int(take.sum()))


def signature():
    return {k:checksum(ROOT/k) for k in ('corridor_bank/prepare.py','corridor_bank/PLAN.md',
        'slot_signal/orbit_eval.py','slot_signal/orbit.json','slot_signal/realtime.json',
        'slot_signal/validation_lock.json','causal_audit/isolated.py','walking_signal/screen.py')}


if __name__=='__main__':
    verify(HERE/'prepare_lock.json',signature())
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows=[]
        for j,r in enumerate(pool.map(one,jobs())):
            if j%12==0:print('input',j+1,flush=True)
            rows.append(r)
    report={yr:{k:sum(s[k] for s,job in zip(rows,jobs()) if yr in ('all',job[0]))
              for k in rows[0]} for yr in ('all',*YEARS)}
    print(report['all'])
    assert report['all']['ticks']==json.loads((ROOT/'slot_signal/realtime.json').read_text('utf8'))['clock']['ticks']
    verify(HERE/'prepared.json',report)
