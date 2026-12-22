"""Check the registered feature stream under one fixed missing survey band per venue."""
import json
import numpy as np
from .registered import Registered
from .coverage import predict,load_models
from .validate import (HERE,ROOT,checksum,geo,load,observations,path,mode,atlas,YEARS,verify)


def main():
    rank = load(HERE/'rank.npz')
    meta = json.loads((ROOT/'survey_gap/training.json').read_text())['models']
    stats = {}
    for yr in YEARS:
        models,_ = load_models(yr,meta[yr])
        catalog = models['full'][1]
        # Select the missing band nearest the known start. No future coordinate input.
        job = yr,'validation',0
        d = mode(load(path(job)),'field')
        index = atlas(geo(yr)[0])
        x,ok = observations(job,d['t'])['combined']
        name = max((f'strict{i}' for i in range(4)),key=lambda k:
                    np.min(abs(models[k][1][:,0]+1j*models[k][1][:,1]-d['ref'].item())))
        model = models[name]
        _,reference,covered = predict(d,(x,ok),model,catalog,index)
        client = Registered(catalog=catalog,model=model,index=index,rank=rank,
                            t0=d['start'][0],ref=d['ref'].item())
        n = min(240,len(d['t']))
        out = []
        for i in range(n):
            out.append(client.step(d['t'][i],d['prior'][i],d['v'][i],x[i],ok[i]))
            if client.covered!=covered[i]:raise ValueError('Coverage disagreement')
        np.testing.assert_allclose(out,reference[:n],atol=1.e-5,rtol=0.,equal_nan=True)
        stats[yr] = dict(ticks=n,model=name,disabled=int((~covered[:n]).sum()),
                         max_delta_m=round(float(np.nanmax(abs(out-reference[:n]))),7))
        print(yr,stats[yr],flush=True)
    verify(HERE/'registered_check.json',dict(results=stats,hashes={f:checksum(HERE/f)
          for f in ('registered.py','registered_check.py','coverage.py','online.py','physical.py')}))


if __name__=='__main__':
    main()
