"""Measure causal corrections that remain close to the frozen reference."""
import json
from collections import Counter
import numpy as np
from . import bounded
from .control import (HERE,OUT,ARMS,pm,hashfile,get,manifest,load_control,verified,path,
                      result,pos,motion,score_walk,summary)
from .evaluate import summarize,sources


def signature():
    return {k:hashfile(HERE/(k+'.py')) for k in ('bounded','followup')}


def main():
    src=signature()
    prior=result('evaluation')
    if prior['source']!=sources():
        raise ValueError('Compare against the published controllers')
    controls=load_control()
    sig=manifest()
    report=dict(source=src,modes={})
    for mode in ARMS:
        rows=[]
        activity={}
        bound={}
        for job in pm.jobs():
            w=verified(path(job,mode),controls)
            d=get(job,sig)
            views={'baseline':w['screen']}
            for k in bounded.POLICIES:
                v=bounded.apply(w,k)
                difference=abs(pos(v)-pos(w['screen']))
                bound[k]=max(bound.get(k,0.),float(difference.max()))
                if bound[k]>bounded.Bounded(k).radius+1.e-6:
                    raise ValueError('Exceeded requested distance')
                views[k]=v
            for k,v in views.items():
                activity.setdefault(k,Counter()).update(motion(w,v))
            rows.append(score_walk(job,d,views))
        print(mode)
        m=summarize(rows,activity)
        for k in ('scores','hands','motion'):
            if m[k]['baseline']!=prior['modes'][mode][k]['baseline']:
                raise ValueError('Reference changed')
        report['modes'][mode]=dict(m,max_separation=bound)
    if src!=signature():
        raise ValueError('Source changed')
    (OUT/'followup.json').write_text(json.dumps(report,indent=2,allow_nan=False),'utf8')


if __name__=='__main__':
    main()
