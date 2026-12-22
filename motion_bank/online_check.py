"""Compare the feature-in, position-out stream against the exact batch control."""
import numpy as np
from time import perf_counter_ns
from .validate import (path,HERE,ROOT,checksum,geo,load,score,observations,cache,mode,atlas,YEARS,MODES,verify)
from .physical import post
from .online import Corrector


def main():
    elapsed,report = [],{}
    rank = load(HERE/'rank.npz')
    for yr in YEARS:
        job = yr,'validation',0
        models = score.load(yr)
        d = load(path(job))
        index = atlas(geo(yr)[0])
        samples = observations(job,d['t'])
        a = load(cache(*job))
        report[yr] = {}
        for k in MODES:
            motion = mode(d,k)
            wireless = k=='combined'
            expected = post(motion,a[k+'_z'],a[k+'_cluster'],a[k+'_prob'],wireless)
            client = Corrector(index=index,model=models[k],rank=rank,ref=d['ref'].item(),
                               t0=d['start'][0],wireless=wireless)
            x,ok = samples[k]
            n = min(320,len(x))
            recorded = {name:[] for name in expected}
            for i in range(n):
                t = perf_counter_ns()
                out = client.step(d['t'][i],motion['prior'][i],d['v'][i],x[i],ok[i])
                elapsed.append((perf_counter_ns()-t)*1.e-6)
                for name,z in out.items():recorded[name].append(z)
            result = {}
            for name,z in recorded.items():
                b = expected[name][:n]
                np.testing.assert_allclose(z,b,atol=1.e-5,rtol=0.,equal_nan=True)
                result[name] = round(float(np.nanmax(abs(z-b))),6)
            report[yr][k]=dict(ticks=n,max_delta_m=result)
        print(yr,report[yr],flush=True)
    verify(HERE/'online_check.json',dict(ticks=len(elapsed),cases=report,
           hashes={f:checksum(HERE/f) for f in ('live.py','online.py','online_check.py','physical.py','model.py')}))
    print('Elapsed ms p50, p95, max:',np.percentile(elapsed,[50,95,100]))


if __name__=='__main__':
    main()
