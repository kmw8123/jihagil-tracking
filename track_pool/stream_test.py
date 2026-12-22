"""Compare live and batch predictions for a fixed prefix of each validation walk."""
from time import perf_counter
import json
import numpy as np
from threadpoolctl import threadpool_limits
from . import train,score,follow,live
from .score import ctl,fit,hashfile,HERE,OUT,verified


def signature():
    return dict(source=score.signature(),**{k:hashfile(HERE/(k+'.py')) for k in ('follow','live','stream_test')})


def main():
    src=signature()
    files=score.predictions()
    controls=ctl.load_control()
    _,sig=ctl.setup()
    new,_=score.verified_matches()
    meta,models=train.trained()
    times=[]
    worst=0.
    accepted=active=changed=0
    for j,job in enumerate(ctl.pm.jobs()):
        w=verified(ctl.path(job,'full'),controls)
        a=ctl.prediction(job,sig)
        b=verified(fit.path(job),new)
        batch=verified(score.file(job,'full',False),files)
        view,d=follow.render(w,batch,'pool')
        engine=live.Live(models)
        n=min(80,len(view))
        output=[]
        for i in range(n):
            t=perf_counter()
            v,accept,live_now,p=engine.step(live.row(w,i,live.KEYS),live.row(a,i,live.MATCH),live.row(b,i,live.MATCH))
            times.append((perf_counter()-t)*1000.)
            if accept!=d['accept'][i] or live_now!=d['active'][i]:
                raise ValueError('Different action')
            for k in ('route','session','ok','usable'):
                np.testing.assert_allclose(p[k][0],batch[k][i],atol=1.e-6,rtol=0.)
            accepted+=int(accept)
            active+=int(live_now)
            output.append(v)
        actual=np.asarray(output)
        np.testing.assert_allclose(actual,view[:n],rtol=0.,atol=1.e-5)
        worst=max(worst,float(np.linalg.norm(actual-view[:n],axis=1).max()))
        changed+=int((abs(ctl.pos(actual)-ctl.pos(w['screen'][:n]))>1.e-5).sum())
        if j%15==14:
            print(j+1,active,changed,flush=True)
    log=dict(mode='full',ticks=len(times),accepted=accepted,active=active,changed=changed,
             maximum_difference_m=worst,ms=np.percentile(times,[50,95]).round(3).tolist())
    print(log,flush=True)
    if signature()!=src or not changed or len(times)!=5040:
        raise ValueError('Incomplete live check')
    log.update(source=src,model=meta['weights'])
    (OUT/'online.json').write_text(json.dumps(log,indent=2,allow_nan=False),'utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
