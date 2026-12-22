"""Apply a single causal rule for missing callbacks on all four development streams."""
from collections import Counter
import json
import numpy as np
from threadpoolctl import threadpool_limits
from . import score,follow,gaps,evaluate,extra
from .score import ctl,MODES,hashfile,HERE,OUT,read,verified
from motion_consistency.evaluate import summarize


def signature():
    return dict(extra=extra.signature(),**{k:hashfile(HERE/(k+'.py')) for k in ('gaps','gap_test')})


def main():
    sig=signature()
    files=score.predictions()
    controls=ctl.load_control()
    src=read('passages-local')
    inputs=ctl.manifest()
    log=dict(source=sig,modes={})
    for mode in MODES:
        rows=[]
        activity={}
        counts=Counter()
        for idx,job in enumerate(ctl.pm.jobs()):
            w=verified(ctl.path(job,mode),controls)
            p=verified(score.file(job,mode,False),files)
            m='full' if mode=='fast' else mode
            survey=ctl.pm.prediction(job,m,'dense')
            if hashfile(survey)!=src[str(idx)+'-'+m]:
                raise ValueError('Prior dense prediction changed')
            dist=ctl.pm.load(survey)
            d=gaps.observations(w)
            t=np.flatnonzero(gaps.gaps(w['fix']))
            b=gaps.candidates(d,dist,t)
            view,mask,active=gaps.routed(w,p,t,b)
            counts.update(gap=int(mask.sum()),active_gap=int((active&mask).sum()),
                           active_other=int((active&~mask).sum()))
            choices=dict(baseline=w['screen'],switch=view)
            for key,v in choices.items():
                activity.setdefault(key,Counter()).update(ctl.motion(w,v))
            data=ctl.get(job,inputs)
            r=ctl.score_walk(job,data,choices)
            with np.load(ctl.pm.source(job),allow_pickle=False) as f:
                i,_=ctl.pm.clock(data,f['POSI'])
            old=r[1]['baseline'][:,1].astype(bool)
            new=r[1]['switch'][:,1].astype(bool)
            counts.update(markers_in_gap=int(mask[i].sum()),gain_in_gap=int((mask[i]&~old&new).sum()),
                          loss_in_gap=int((mask[i]&old&~new).sum()))
            rows.append(r)
        print(mode,dict(counts),flush=True)
        out=summarize(rows,activity)
        if out['scores']['baseline']!=read('evaluation')['modes'][mode]['scores']['baseline']:
            raise ValueError('Wrong control')
        log['modes'][mode]=dict(out,events=counts)
    if sig!=signature():
        raise ValueError('Data or algorithm changed')
    (OUT/'gaps.json').write_text(json.dumps(log,indent=2,allow_nan=False),'utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
