"""Use the same distance rule on rapid radio and field corrections."""
from collections import Counter
import json
import numpy as np
from threadpoolctl import threadpool_limits
from aihub71420.advantage import render,decide
from aihub71420.timing import read as timing,load as cached
from stride_field.merge import align,display
from stride_field.replay import previous,summary,motion,score_walk,pm,get,manifest
from .train import HERE,OUT,hashfile,read,verified
from .audit import file,setup,prediction,pos,pursuit
from .compare import methods


def local_step(screen,fast):
    """Suppress corrections under a metre. Retain them fully at four metres."""
    delta=pos(fast)-pos(screen)
    strength=((abs(delta)-1.)/3.).clip(0.,1.)
    return pursuit(screen,pos(screen)+delta*strength)


def main():
    _,p=setup()
    before=read('compare')
    inputs=manifest()
    files=read('views')
    members=previous()[1]
    sig=timing('timing')
    rows=[]
    smooth={}
    result=dict(source=hashfile(HERE/'joint.py'))
    for job in pm.jobs():
        data=prediction(job,p)
        sample=cached(job,'full',sig)
        d=get(job,inputs)
        w=verified(file(job,'full'),files)
        fast=render(sample['screen'],*decide(sample,members),'balanced')
        original=methods(w,data)
        views=dict(baseline=w['route'],regular=original['zone'])
        a=align(data,'route')
        for name,screen in [('fast',fast),('both',local_step(sample['screen'],fast))]:
            base=dict(w,screen=screen)
            base['route']=display(base,a)
            views[name]=methods(base,data)['zone']
        for k,v in views.items():
            smooth.setdefault(k,Counter()).update(motion(w,v))
        rows.append(score_walk(job,d,views))
    scores=summary(rows)
    for k,m in smooth.items():
        m['ratio']=round(m.pop('distance')/m.pop('imu'),6)
        r=scores[k]
        print(k,r['pass3'],r['pass5'],r['changes_joint'],r['p90_m'],m['reverse'],m['reverse_2s'],
              r['vs_baseline']['5m'],flush=True)
    for k,branch in [('regular','full'),('fast','full_fast')]:
        ref=before['modes'][branch]['scores']['zone']
        if any(scores[k][f]!=n for f,n in ref.items() if f!='vs_baseline'):
            raise ValueError('Reconstruction mismatch')
    result.update(scores=scores,motion=smooth,
                  hands=summary([r for r in rows if r[0][0] in ('2018','2019')]))
    if result['source']!=hashfile(HERE/'joint.py'):
        raise ValueError('Source mismatch')
    (OUT/'joint.json').write_text(json.dumps(result,indent=2,allow_nan=False),'utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
