"""Use measured scan availability to blend two causal estimates on the same layer."""
from collections import deque,Counter
import numpy as np
from threadpoolctl import threadpool_limits
from track_pool.score import ctl,verified,MODES
from track_pool.follow import cap
from motion_consistency.evaluate import summarize
from . import audit,evaluate
from .collect import HERE,hashfile,manifest,get,pm,read,save


def signature():
    return dict(eval=evaluate.signature(),switch=hashfile(HERE/'radio.py'))


class Availability:
    """No access to target route, evaluation marker times, or reception condition."""
    def __init__(self):
        self.window=deque(maxlen=25)
        self.pos=None

    def step(self,baseline,correction,received):
        self.window.append(bool(received))
        eligible=len(self.window)==self.window.maxlen and sum(self.window)<2
        if baseline[2]!=correction[2] or not np.isfinite(baseline).all() or not np.isfinite(correction).all():
            raise ValueError('Different floors or invalid position')
        target=complex(*(correction if eligible else baseline)[:2])
        if self.pos is None:
            self.pos=target
        self.pos+=cap(target-self.pos,1.5)
        return (self.pos.real,self.pos.imag,baseline[2]),eligible


def replay(fix,views):
    baseline=views['baseline']
    outcomes=dict(baseline=baseline)
    for k,alt in [('power',views['power_pool']),('turn',views['turn_pool']),
                  ('mean',(views['power_pool']+views['turn_pool'])*.5)]:
        c=Availability()
        xy,on=zip(*(c.step(*a) for a in zip(baseline,alt,np.isfinite(fix[:,3]),strict=True)))
        outcomes[k]=np.asarray(xy)
    return outcomes,np.array(on)


def main():
    src=signature()
    models=read('evaluation')
    if src['eval']!=models['source']:
        raise ValueError('Unverified display')
    controls=ctl.load_control()
    data=manifest()
    rows={m:[] for m in MODES}
    activity={m:{} for m in MODES}
    count={m:Counter() for m in MODES}
    people=[]
    for job in pm.jobs():
        d=get(job,data)
        for m in MODES:
            w=verified(ctl.path(job,m),controls)
            old=verified(evaluate.path(job,m),models['files'])
            views,active=replay(w['fix'],old)
            for key,v in views.items():
                activity[m].setdefault(key,Counter()).update(ctl.motion(dict(w,screen=old['baseline']),v))
            rows[m].append(ctl.score_walk(job,d,views))
            with np.load(pm.source(job),allow_pickle=False) as f:
                y=f['POSI']
            i,_=pm.clock(d,y)
            if m=='full':
                people.append(audit.details(job,d,w,y))
            count[m].update(ticks=int(active.sum()),markers=int(active[i].sum()))
    log=dict(source=src,modes={})
    for mode in MODES:
        print(mode,dict(count[mode]))
        r=summarize(rows[mode],activity[mode])
        log['modes'][mode]=dict(r,strata=audit.aggregate(rows[mode],people),activation=count[mode])
    if signature()!=src:
        raise ValueError('Changed source')
    save('radio',log)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
