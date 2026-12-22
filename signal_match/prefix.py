"""Does the new estimator change the past when later observations arrive?"""
import numpy as np
from .followup import HERE,verify,load,replay,YEARS,path,source
from .features import build
from .extract import target


def audit(job,models,w):
    with np.load(path(job),allow_pickle=False) as f:d=dict(f)
    with np.load(source(job),allow_pickle=False) as f:acc=f['ACCE']
    with np.load(target(job),allow_pickle=False) as f:aux=dict(f)
    t = d['t']
    full = replay(d,models,build(t,acc,aux),w,True)
    worst = 0.
    for j in [len(t)//3,len(t)*2//3]:
        cut = t[j-1]
        short = {k:(v[:j] if k in ('v','t','prior') else v) for k,v in d.items()
                 if k in ('t','v','prior','start','ref')}
        features = build(t[:j],acc[acc[:,0]<=cut],{k:q[q[:,0]<=cut] for k,q in aux.items()})
        partial = replay(short,models,features,w,True)
        for k,x in partial.items():
            np.testing.assert_allclose(x,full[k][:j],rtol=0.,atol=1.e-6,equal_nan=True)
            worst = max(worst,float(np.nanmax(abs(x-full[k][:j]))))
    return worst


if __name__=='__main__':
    with np.load(HERE/'gate.npz',allow_pickle=False) as f:w=dict(f)
    data = {yr:audit((yr,'validation',0),load(yr),w) for yr in YEARS}
    verify(HERE/'prefix.json',dict(record=0,cutoffs=['1/3','2/3'],max_changes=data))
    print(data)
