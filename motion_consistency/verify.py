"""Replay the new learner directly from magnetometer features, without reading labels."""
from time import perf_counter
import json
import numpy as np
from threadpoolctl import threadpool_limits
from field_timing.live import D_KEYS,W_KEYS,recent_frames
from field_timing.audit import file
from . import fit,live
from .control import (HERE,OUT,pm,hashfile,get,manifest,read,verified,
                     setup,prediction,result,pos)
from .evaluate import sources,inputs,alt_screen
from .align import alternatives


def signature():
    return {k:hashfile(HERE/(k+'.py')) for k in ('live','verify')}


def main():
    sig=manifest()
    history=read('views')
    _,old=setup()
    files,meta=inputs()
    _,model=fit.model()
    archive=result('matched')['survey']
    log=dict(source=signature(),evaluation=sources(),model=meta['model'])
    timing=[]
    changed=active=0
    worst=0.
    errors=0
    year=None
    for i,job in enumerate(pm.jobs()):
        if year!=job[0]:
            year=job[0]
            bank=fit.local(fit.survey(year,archive[year]))
        d=get(job,sig)
        prev=prediction(job,old)
        new=verified(fit.path(job),files)
        w=verified(file(job,'sparse'),history)
        expected=alt_screen(w,alternatives(prev,new)['fused'])
        matcher=live.Matcher(bank,model)
        controller=live.Live()
        n=min(len(expected),80)
        actual=[]
        for j in range(n):
            t=perf_counter()
            a=recent_frames(prev,D_KEYS,j)
            b=matcher.step(a['v'],a['level'],d['mag'][j],d['valid'][j])
            v=controller.step(a,b,recent_frames(w,W_KEYS,j))
            timing.append((perf_counter()-t)*1000.)
            active+=int(np.any(b['route']>0.))
            if not np.allclose(b['route'],new['route'][j],atol=1.e-6,rtol=0.):
                errors+=1
            actual.append(v)
        actual=np.array(actual)
        changed+=int((abs(pos(actual)-pos(w['route'][:n]))>1.e-5).sum())
        worst=max(worst,float(np.linalg.norm(actual-expected[:n],axis=1).max()))
        if i%15==14:
            print('walks',i+1,'max',worst,'different matches',errors,flush=True)
    log.update(mode='sparse',walks=len(pm.jobs()),ticks=len(timing),active=active,
               worst_m=worst,changed=changed,score_mismatches=errors,
               latency_ms=np.percentile(timing,[50,95]).round(3).tolist())
    print({k:v for k,v in log.items() if k not in ['source','evaluation','model']},flush=True)
    if worst>1.e-5 or not active or not changed or log['source']!=signature() or errors:
        raise ValueError('Discrepancy in sequential inference')
    (OUT/'verified.json').write_text(json.dumps(log,indent=2,allow_nan=False),'utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
