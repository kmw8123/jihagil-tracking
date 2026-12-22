"""Stream vs batch parity on development-only prefixes, including missing radio."""
import json
import numpy as np
from .validate import jobs,load,cache,MODES,HERE,checksum,verify,signature
from .model import evidence,adjust
from .stream import Calibrator


def sample(job,mode,beta):
    d=load(cache(job,mode))
    level=np.where(np.isfinite(d['prior']).all(1),d['prior'][:,2],np.nan)
    n=min(240,len(level))
    x=evidence(d['pts'],d['p'][:n],level[:n],d['active'][:n],d['take'][:n])
    batch=adjust(d['active'][:n],x,beta)
    online=Calibrator(d['pts'],beta)
    maximum=0.
    for i in range(n):
        z=online.step(d['t'][i],level[i],d['active'][i],d['take'][i],d['p'][i])
        maximum=max(maximum,max(abs(z[k]-batch[k][i]) for k in batch))
    if maximum>1.e-5:raise ValueError('Streaming and batch differ')
    return n,maximum


if __name__=='__main__':
    verify(HERE/'validation_lock.json',signature())
    beta=np.asarray(json.loads((HERE/'training.json').read_text('utf8'))['beta'])
    meta={k:checksum(HERE/k) for k in ('stream.py','sample.py')}
    for mode in MODES:
        scores=[sample(job,mode,beta) for job in jobs() if job[2] in (0,1)]
        meta[mode]=dict(records=len(scores),ticks=sum(n for n,_ in scores),
                        maximum_m=round(float(max(m for _,m in scores)),7))
        print(mode,meta[mode],flush=True)
    verify(HERE/'sample.json',meta)
