"""Ablate the local correction under identical display and gating policies."""
from .validate import map_index,choose,run,save,load,local,replay,score,checksum,verify,HERE,ROOT,evaluate
import json
import numpy as np


def one(job):
    d=load(local(job))
    data=load(local(job,'filtered'))
    base=d['z']
    gap=data['z']-base
    mapped=choose(base,data['z'],data['c'],data['age'])['local']
    solo=run(d,map_index(job[0]),size=1)
    unmap=run(d,None)
    alt=dict(mapped=mapped,one_branch=choose(base,*solo)['local'],no_map=choose(base,*unmap)['local'])
    alt['soft']=base+gap*np.clip(1.-abs(gap)/8.,0.,1.)*.75
    alt['trust']=base+np.where(abs(gap)<=6.,gap*data['c'],0.)
    v=d['active']
    heading=v/abs(v).clip(1.e-9)
    along=heading*(np.conj(heading)*(mapped-base)).real
    alt['along']=base+along
    alt['across']=mapped-along
    out=replay(d,alt)
    for name,r in [('mapped','local')]:
        np.testing.assert_allclose(out[name],data[r],atol=1.e-6,rtol=0.)
    for name,z in [('single',solo[0]),('unmapped',unmap[0])]:
        np.testing.assert_allclose(replay(d,{name:z})[name],data[name],atol=1.e-6,rtol=0.)
    return score(job,d,out)


def lock():
    return {n:checksum(ROOT/n) for n in ('corridor_bank/validation.json','corridor_bank/validation_lock.json',
                                       'corridor_bank/factor.py','corridor_bank/FACTOR.md')}


if __name__=='__main__':
    verify(HERE/'factor_lock.json',lock())
    report=evaluate(one)
    ref=json.loads((HERE/'validation.json').read_text('utf8'))
    for site,v in report['scores'].items():
        assert v['mapped']==ref['scores'][site]['local']
    verify(HERE/'factor.json',report)
