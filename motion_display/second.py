"""Second comparison. Reuse the original score and reject any baseline change."""
import numpy as np
from .validate import (HERE,ROOT,verify,checksum,signature,jobs,MODES,load,cache,trial,output,
                       mix,corrected,reference_name,source,diagnostic,score,summarize)
from .gentle import replay


def one(job):
    if job not in jobs() or job[1]!='validation':raise ValueError('Only existing development walks')
    paths={}
    for mode in MODES:
        d=load(cache(job,mode))
        q=load(output(job,mode))
        z=mix(d,q)['ramp']
        view=replay(d,q,z)
        if mode=='full':view={k:corrected(job,d,v) for k,v in view.items()}
        ref=load(trial(job,mode,'final'))[reference_name(mode)]
        np.testing.assert_allclose(view['prior'],ref,atol=1.e-6,rtol=0.)
        paths[mode]=d,z,view
    with np.load(source(job),allow_pickle=False) as f:y=f['POSI']
    return {m:(score(job,d,v),diagnostic(d,z,v,y)) for m,(d,z,v) in paths.items()}


def lock():
    return {k:checksum(HERE/k) for k in ('lock.json','validation.json','second.py','gentle.py')}


if __name__=='__main__':
    verify(HERE/'lock.json',signature())
    verify(HERE/'second_lock.json',lock())
    rows=[]
    for j,job in enumerate(jobs()):
        rows.append(one(job))
        if j%12==0:print(j+1,flush=True)
    verify(HERE/'second.json',summarize(rows))
