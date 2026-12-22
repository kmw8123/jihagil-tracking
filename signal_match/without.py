"""No Wi-Fi or Bluetooth observations at runtime, including in the earlier tracker."""
import json
import numpy as np
from .score import (YEARS,VAL,HERE,source,verify,checksum,path,load,grade,collect,shift,
                    likelihood,votes)
from .features import magnetic
from .confidence import alternatives
from .extract import target


def run(yr):
    with np.load(HERE/'gate.npz',allow_pickle=False) as f:w=dict(f)
    model = load(yr)['field']
    for i in range(VAL[yr]):
        job = yr,'validation',i
        with np.load(path(job),allow_pickle=False) as f:
            d = {k:f[k] for k in ('t','start','ref','origin','v','pressure','plain')}
            d['prior'] = d.pop('plain')
        with np.load(source(job),allow_pickle=False) as a,np.load(target(job),allow_pickle=False) as b:
            field = magnetic(d['t'],a['ACCE'],b['MAGN'])
        pts,p = likelihood(model,field)
        delta,confidence = votes(d['prior'],d['v'],pts,p)
        alt = alternatives(d,pts,p,w)
        alt.update(prior=d['prior'],field=shift(d['prior'],delta,confidence,d['t'],d['start'][0],d['ref'].item()))
        yield grade(job,d,alt)


def signature():
    return {k:checksum(HERE/k) for k in ('without.py','followup_lock.json','validation_lock.json',
                                         'gate.npz','training.json','SENSORS.md')}


if __name__=='__main__':
    verify(HERE/'without_lock.json',signature())
    ref = json.loads((HERE/'validation.json').read_text())
    stats = collect([r for yr in YEARS for r in run(yr)])
    for yr,group in stats.items():
        r = group['all']
        print(yr,[(n,x['pass5'],x['pass3'],x['p90_m']) for n,x in r.items()])
        for k in ('pass5','pass3','floor_count','wrong_xy_only','wrong_floor_only','wrong_both','p90_m'):
            assert r['prior'][k]==ref[yr]['all']['plain'][k]
            if yr in ('2018','2019','2020','2025'):assert r['field'][k]==ref[yr]['all']['field'][k]
    verify(HERE/'without.json',stats)
