"""Match online decisions against batched predictions with no reference timing input."""
from pathlib import Path
import json
from time import perf_counter
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from .advantage_train import MODEL,source,ARMS,HERE
from .advantage import decide
from .timing import pm,read,ROOT,hashfile,load
from .glide import glide
from .live_advantage import Live,INPUTS


def check():
    sig=read('timing')
    record=read('advantage-eval')
    cfg=record['training']
    if cfg['weights']!=hashfile(MODEL) or cfg['source']!=source():
        raise ValueError('Weights changed')
    for key,code in record['source'].items():
        if hashfile(HERE/(key+'.py'))!=code:
            raise ValueError('Evaluation changed')
    model=joblib.load(MODEL)
    members=[model[name] for name in ARMS]
    elapsed=[]
    errors=[]
    walks=0
    # Include a fixed prefix of every walk, no selection by fixes or label times.
    for job in pm.jobs():
        w=load(job,'full',sig)
        expected=glide(w,*decide(w,members))
        live=Live(members)
        n=min(len(expected),64)
        for i in range(n):
            start=perf_counter()
            row=live.step(*(w[k][i] for k in INPUTS))
            elapsed.append((perf_counter()-start)*1000.)
            np.testing.assert_allclose(row,expected[i],rtol=0.,atol=1.e-6)
            errors.append(np.nanmax(np.abs(row-expected[i]),initial=0.))
        walks+=1
    result=dict(walks=walks,frames=len(elapsed),maximum_abs_difference=float(max(errors)),
                 display_only_ms_p50_p95=np.percentile(elapsed,[50,95]).round(3).tolist(),
                 weights=cfg['weights'],live=hashfile(HERE/'live_advantage.py'),
                 script=hashfile(Path(__file__)))
    print(result,flush=True)
    (ROOT/'advantage-live.json').write_text(json.dumps(result,indent=2),'utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        check()
