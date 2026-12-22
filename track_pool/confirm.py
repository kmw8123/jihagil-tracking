"""Delay only the backwards component of an unsupported change for one tick."""
from math import isfinite
from collections import Counter
import json
import numpy as np
from threadpoolctl import threadpool_limits
from aihub71420.glide import cap
from motion_consistency.evaluate import summarize
from . import score,follow,gaps,gap_test
from .score import ctl,MODES,hashfile,HERE,OUT,read,verified


def dot(a,b):
    return (a.conjugate()*b).real


class Confirm:
    def __init__(self):
        self.pos=self.level=None
        self.previous=self.motion=0j
        self.held=False

    def step(self,row,step,block):
        z=complex(*row[:2])
        f=row[2]
        if not (isfinite(f) and np.isfinite(z)):
            self.__init__()
            return tuple(row),False
        if not np.isfinite(step):
            raise ValueError('Displacement unavailable')
        if self.pos is None:
            self.pos=z
        delta=z-self.pos
        same=not block and f==self.level
        # A phone-estimated turn or movement supporting this direction takes priority.
        supports=abs(step)>.1 and (dot(step,delta)>0. or dot(step,self.motion)<0.)
        braking=(same and not self.held and not supports and abs(self.previous)>.1
                 and dot(delta,self.previous)<0.)
        if braking:
            # Preserve lateral movement. The next tick can fully catch up if needed.
            unit=self.previous/abs(self.previous)
            delta-=unit*dot(delta,unit)
        movement=cap(delta,1.5)
        self.pos+=movement
        self.previous=movement if same else 0j
        self.motion=step if not block else 0j
        self.level=f
        self.held=braking
        return (self.pos.real,self.pos.imag,f),braking


def confirm(w,s):
    c=Confirm()
    restricted=w['take']|(s[:,2]!=w['level'])
    view,state=zip(*(c.step(*a) for a in zip(s,w['active'],restricted,strict=True)))
    return np.array(view),int(sum(state))


def signature():
    return dict(base=gap_test.signature(),confirm=hashfile(HERE/'confirm.py'))


def main():
    sig=signature()
    files=score.predictions()
    controls=ctl.load_control()
    src=read('passages-local')
    inputs=ctl.manifest()
    adaptive=read('gaps')
    if adaptive['source']!=sig['base']:
        raise ValueError('Different controls')
    primary=read('evaluation')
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
            t=np.flatnonzero(gaps.gaps(w['fix']))
            b=gaps.candidates(gaps.observations(w),ctl.pm.load(survey),t)
            switch=gaps.routed(w,p,t,b)[0]
            choices=dict(baseline=w['screen'],single=follow.render(w,p,'single')[0],switch=switch)
            for key,s in list(choices.items()):
                v,n=confirm(w,s)
                counts[key]+=n
                choices[key+'_confirm']=v
            for key,v in choices.items():
                activity.setdefault(key,Counter()).update(ctl.motion(w,v))
            rows.append(ctl.score_walk(job,ctl.get(job,inputs),choices))
        print(mode,dict(counts),flush=True)
        out=summarize(rows,activity)
        for key,source in [('baseline',primary),('single',primary),('switch',adaptive)]:
            for group in ('motion','hands','scores'):
                if out[group][key]!=source['modes'][mode][group][key]:
                    raise ValueError('Wrong display')
        log['modes'][mode]=dict(out,held=counts)
    if sig!=signature():
        raise ValueError('Different code')
    (OUT/'confirm.json').write_text(json.dumps(log,indent=2,allow_nan=False),'utf8')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
