"""Follow-up to the bounded controller. Do not filter every sample."""
from collections import Counter
import json
import numpy as np
from .control import (HERE,OUT,ARMS,pm,hashfile,get,manifest,load_control,verified,path,
                      result,pos,motion,score_walk)
from .evaluate import summarize
from .conflict import guarded,METHODS


def signature():
    return {k:hashfile(HERE/(k+'.py')) for k in ('bounded','conflict','conflict_test')}


def main():
    src=signature()
    controls=load_control()
    sig=manifest()
    log=dict(source=src,modes={})
    for mode in ARMS:
        rows=[]
        activity={}
        acts=Counter()
        max_sep={}
        for job in pm.jobs():
            w=verified(path(job,mode),controls)
            d=get(job,sig)
            views={'baseline':w['screen']}
            for k in METHODS:
                v,n=guarded(w,k)
                acts[k]+=n
                max_sep[k]=max(max_sep.get(k,0.),float(abs(pos(v)-pos(w['screen'])).max()))
                if max_sep[k]>1.000001:
                    raise ValueError('Exceeded requested distance')
                views[k]=v
            for k,v in views.items():
                activity.setdefault(k,Counter()).update(motion(w,v))
            rows.append(score_walk(job,d,views))
        print(mode)
        m=summarize(rows,activity)
        if m['scores']['baseline']!=result('audit')['modes'][mode]['score']:
            raise ValueError('Reference changed')
        log['modes'][mode]=dict(m,events=acts,max_separation=max_sep)
    if src!=signature():
        raise ValueError('Controller changed')
    (OUT/'guard.json').write_text(json.dumps(log,indent=2,allow_nan=False),'utf8')


if __name__=='__main__':
    main()
