"""Confirm one scan at a time and batch replay agree on all development walks."""
from collections import Counter
import numpy as np
from threadpoolctl import threadpool_limits
from aihub71420 import timing
from . import train,replay,evidence,experts,live
from .train import HERE,digest,dump


def main():
    stats = Counter()
    meta,model = train.ready()
    stations,hashes = timing.station_models()
    if meta['experts']!=hashes:
        raise ValueError('Changed station models')
    gate = live.Gate(model)
    for job in timing.pm.jobs():
        site,part,i = job
        if part!='validation':
            raise ValueError('Development only')
        w = replay.inputs(site,i)
        ev = timing.observe(job,'full',w['t'][0])
        fix,ex = experts.compute(ev,w['t'],stations,*timing.load_map(site))
        np.testing.assert_array_equal(fix,w['fix'])
        args = [w[k] for k in ('level','active','prior','target')]
        keep,valid,risks = evidence.decision(model,*args,fix,ex)
        gate.reset()
        retained = []
        active = []
        ps = []
        for frame in zip(w['t'],*args,fix,ex,strict=True):
            measurement,p = gate.update(*frame)
            retained.append(measurement)
            active.append(p is not None)
            ps.append(p or 0.)
            if len(gate.window.rows)>32:
                raise ValueError('Unbounded state')
        np.testing.assert_array_equal(active,valid)
        np.testing.assert_allclose(ps,risks,rtol=0,atol=1.e-10)
        np.testing.assert_array_equal(retained,np.where(keep[:,None],fix,np.nan))
        stats.update(walks=1,ticks=len(fix),scans=int(ex[:,0].sum()),eligible=int(valid.sum()),
                     withheld=int((~keep).sum()))
    src = {k:digest(HERE/k) for k in ('training.json','live.py','stream_check.py','replay.py')}
    print(dict(stats))
    dump(HERE/'stream.json',dict(source=src,stats=stats))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
