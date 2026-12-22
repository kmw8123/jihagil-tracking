"""Observe the common movement separately from disagreements between estimators."""
import json
from collections import Counter
import numpy as np
from field_timing.audit import file
from .control import (HERE,OUT,ARMS,pm,hashfile,get,manifest,load_control,verified,path,
                      result,pos,motion,score_walk,read)
from .evaluate import summarize
from .difference import apply,POLICIES


def signature():
    return {k:hashfile(HERE/(k+'.py')) for k in ('bounded','difference','paired')}


def main():
    src=signature()
    controls=load_control()
    history=read('views')
    sig=manifest()
    log=dict(source=src,modes={})
    for mode in ARMS:
        rows=[]
        events=Counter()
        activity={}
        for job in pm.jobs():
            w=verified(path(job,mode),controls)
            d=get(job,sig)
            if mode=='fast':
                slow=verified(path(job,'full'),controls)['screen']
            else:
                slow=verified(file(job,mode),history)['route']
            views={'baseline':w['screen'],'slow':slow}
            delta=abs(pos(w['screen'])-pos(slow))
            events.update(equal=int((delta<=1.e-5).sum()),large=int((delta>1.).sum()))
            for k in POLICIES:
                views[k]=apply(w,slow,k)
            for k,v in views.items():
                activity.setdefault(k,Counter()).update(motion(w,v))
            rows.append(score_walk(job,d,views))
        print(mode)
        m=summarize(rows,activity)
        if m['scores']['baseline']!=result('audit')['modes'][mode]['score']:
            raise ValueError('Reference changed')
        old=read('joint')['scores']['regular'] if mode=='fast' else read('compare')['modes'][mode]['scores']['baseline']
        if any(m['scores']['slow'][k]!=v for k,v in old.items() if k!='vs_baseline'):
            raise ValueError('Divergent comparison stream')
        log['modes'][mode]=dict(m,events=events)
    if src!=signature():
        raise ValueError('Controller changed')
    (OUT/'paired.json').write_text(json.dumps(log,indent=2,allow_nan=False),'utf8')


if __name__=='__main__':
    main()
