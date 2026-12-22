"""Cross-check upcoming-gain policy with one sample at a time. No reference markers."""
import json
from time import perf_counter
from threadpoolctl import threadpool_limits
import numpy as np
from .audit import setup,file,prediction,pm
from .train import read,trained,verified,HERE,OUT,hashfile
from .evidence import predict
from .steer import render
from .live import Live,W_KEYS,D_KEYS,recent_frames


def main():
    _,p=setup()
    sig=read('views')
    fit,models=trained()
    samples=0
    err=[]
    latency=[]
    active={'future':0,'smooth':0}
    walks=0
    trace_diff=0
    for job in pm.jobs():
        data=prediction(job,p)
        w=verified(file(job,'sparse'),sig)
        a,eligible,scores=predict(w,data,models)
        for policy in active:
            y,fire,tracking=render(w,w['route'],a,eligible,scores,policy)
            live=Live(models,policy)
            for i in range(min(80,len(y))):
                started=perf_counter()
                s,b,c=live.step(recent_frames(w,W_KEYS,i),recent_frames(data,D_KEYS,i))
                latency.append((perf_counter()-started)*1000)
                err.append(float(np.linalg.norm(np.asarray(s)-y[i])))
                active[policy]+=int(c)
                samples+=1
                trace_diff+=int(b!=fire[i] or c!=tracking[i])
        walks+=1
        if walks%20==0:
            print(walks,active,max(err),flush=True)
    result=dict(walks=walks,samples=samples,active=active,difference=max(err),
                discrepancies=trace_diff,p50_p95_ms=np.percentile(latency,[50,95]).round(3).tolist(),
                source={k:hashfile(HERE/(k+'.py')) for k in ('verify','live','steer','evidence')},
                model=fit['weights'])
    print(result,flush=True)
    (OUT/'check.json').write_text(json.dumps(result,indent=2,allow_nan=False),'utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
