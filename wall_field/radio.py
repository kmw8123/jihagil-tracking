"""Rebuild orientation-independent radio likelihoods from previously trained weights."""
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from heading_rescue import validate as old
from slot_signal.orbit import missing
from . import control as c


def signature():
    src=['slot_signal/orbit_train.json','slot_signal/orbit_eval.py','slot_signal/orbit.py',
         'heading_rescue/model.py','heading_rescue/validate.py','heading_rescue/gap.py']
    return {k:c.hashfile(c.HERE.parent/k) for k in src}|dict(radio=c.hashfile(Path(__file__)))


def path(job):
    if job not in c.pm.jobs() or job not in old.jobs():
        raise ValueError('Unregistered walk')
    return c.OUT/f'radio-{job[0]}-{job[2]}.npz'


def build(job):
    d,q=old.step(job)
    o=old.inertial(job,d)
    arc=old.relative(o['turn'],abs(q['v']))
    pts,p=old.ablated(job,d,old.relative(o['turn'],abs(d['v'])))
    with np.load(c.pm.cache(job,'full'),allow_pickle=False) as w:
        np.testing.assert_array_equal(w['t'],d['t'])
        np.testing.assert_allclose(abs(w['delta']),abs(arc),atol=1.e-6,rtol=0)
        absent=missing(w['mag'])
        active=w['active']
        take=w['take']
    return dict(arc=arc,pts=pts,p=p,absent=absent,active=active,take=take)


def main():
    src=signature()
    info=dict(source=src,files={},absent=0,walks=0)
    for i,job in enumerate(c.pm.jobs()):
        r=build(job)
        p=path(job)
        np.savez(p,**r)
        info['files'][p.name]=c.hashfile(p)
        info['absent']+=int(r['absent'].sum())
        info['walks']+=int(r['absent'].any())
        if i%10==0:
            print('walks',i+1,flush=True)
    if src!=signature() or len(info['files'])!=63:
        raise ValueError('Unverified radio replay')
    print('affected',info['walks'],info['absent'])
    c.save('radio',info)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
