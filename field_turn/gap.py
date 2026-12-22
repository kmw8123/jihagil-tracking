"""Validate gating by recent eligible scans, without exposing the simulated reception mode."""
from collections import Counter
import json
import numpy as np
from threadpoolctl import threadpool_limits
from track_pool import follow,score,gaps,gap_test
from track_pool.score import verified,ctl,MODES
from motion_consistency.evaluate import summarize
from . import audit,predict,near
from .collect import HERE,hashfile,manifest,get,pm,read,save


def signature():
    return dict(near=near.signature(),previous=gap_test.signature(),apply=hashfile(HERE/'gap.py'))


def supplement(w,mask,x):
    # Allow the angle model to modify the screen only during a sustained
    # shortage of usable Wi-Fi scans. Discard targets when reception returns.
    valid,select,count,z=near.proposal(w,x)
    c=follow.Follow(once=True)
    view=[]
    on=0
    for s,v,ok,ready,p in zip(w['screen'],w['active'],valid&mask,select&(count>=2),z,strict=True):
        u,_,enabled=c.step(s,v,ok,ready,p,0j)
        view.append(u)
        on+=int(enabled)
    return np.array(view),on


def main():
    src=signature()
    matches=predict.matches()
    controls=ctl.load_control()
    prior=score.predictions()
    inputs=score.read('passages-local')
    previous=json.loads((HERE.parent/'track_pool'/'metrics.json').read_text('utf8'))
    data=manifest()
    meta=dict(source=src,weights=matches['weights'],modes={})
    rows={m:[] for m in MODES}
    motions={m:{} for m in MODES}
    events={m:Counter() for m in MODES}
    people=[]
    for i,job in enumerate(pm.jobs()):
        matched=near.peaks(verified(predict.path(job,'turn'),matches['files']))
        d=get(job,data)
        for mode in MODES:
            w=verified(ctl.path(job,mode),controls)
            old=verified(score.file(job,mode,False),prior)
            s=follow.render(w,old,'single')[0]
            m='full' if mode=='fast' else mode
            path=pm.prediction(job,m,'dense')
            if hashfile(path)!=inputs[str(i)+'-'+m]:
                raise ValueError('Changed passage model')
            t=np.flatnonzero(gaps.gaps(w['fix']))
            aux=gaps.candidates(gaps.observations(w),pm.load(path),t)
            switch,mask,active=gaps.routed(w,old,t,aux)
            views=dict(baseline=s,switch=switch)
            for name,key in [('baseline','angle'),('switch','combined')]:
                views[key],count=supplement(dict(w,screen=views[name]),mask,matched)
                events[mode][key]+=count
            for key,v in views.items():
                motions[mode].setdefault(key,Counter()).update(ctl.motion(w,v))
            rows[mode].append(ctl.score_walk(job,d,views))
            if mode=='full':
                with np.load(pm.source(job),allow_pickle=False) as f:
                    people.append(audit.details(job,d,w,f['POSI']))
        if i%15==14:
            print('walks',i+1,flush=True)
    for m in MODES:
        print(m,flush=True)
        out=summarize(rows[m],motions[m])
        strata=audit.aggregate(rows[m],people)
        prev=previous['adaptive']['modes'][m]
        if strata['baseline']!=read('audit')['modes'][m]['single']:
            raise ValueError('Baseline mismatch')
        for key,v in prev['scores']['switch'].items():
            if key!='vs_baseline' and out['scores']['switch'][key]!=v:
                raise ValueError('Switch coverage changed')
        # Compare combined to the exact switch, not just to the new main baseline.
        paired=[(code,dict(baseline=a['switch'],combined=a['combined'])) for code,a in rows[m]]
        compared=ctl.summary(paired)['combined']['vs_baseline']
        meta['modes'][m]=dict(out,strata=strata,active=events[m],vs_switch=compared)
    if signature()!=src:
        raise ValueError('Changed gap experiment')
    save('gap',meta)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
