"""Post-hoc display study. Move with observed motion and limit residual catch-up."""
from collections import deque
from route_transfer.online import cap,dot
from . import rank

NAMES=('inertia','model','adaptive','combined')


class Ease:
    def __init__(self,adaptive):
        self.history=deque(maxlen=4)
        self.adaptive=adaptive
        self.position=None
        self.delta=0j

    def tick(self,target,step):
        desired=complex(*target[:2])
        if self.position is None:
            self.position=desired
            self.floor=target[2]
            return tuple(target)
        if target[2]!=self.floor:
            self.history.clear()
            self.floor=target[2]
        self.history.append(step)
        course=sum(self.history)
        walked=sum(abs(v) for v in self.history)
        # Corrections are not allowed to override a consistent sensor heading
        # as quickly as they can when approaching a turn or a stop.
        alpha=.20
        speed=.36
        if self.adaptive and walked>1. and abs(course)>.80*walked:
            speed=.52
            alpha=.32
        intended=step+cap(alpha*(desired-self.position-step),speed)
        if self.adaptive and abs(course)>.8 and abs(course)>.80*walked:
            u=course/abs(course)
            intended-=min(0.,dot(intended,u))*u*.85
        if abs(self.delta)>.25 and dot(self.delta,intended)<-.5*abs(intended)*abs(self.delta):
            if abs(step)<.15 or dot(intended,step)<.5*abs(step)*abs(intended):
                intended=cap(intended,.24)
        self.delta=cap(intended,1.5)
        self.position+=self.delta
        return self.position.real,self.position.imag,self.floor


def choose(tables):
    rows=[tables[k] for k in ('full','sparse','none')]
    options={}
    for name in ('prior',*NAMES):
        new=[r['scores'][name] for r in rows]
        old=[r['scores']['prior'] for r in rows]
        if any(b['pass5']<a['pass5'] or b['p90_m']>a['p90_m']*1.10+1.
               or r['screens'][name]['reverse_4']>r['screens']['prior']['reverse_4']
               for r,a,b in zip(rows,old,new,strict=True)):
            continue
        options[name]=[sum(b['pass5'] for b in new),sum(b['pass3'] for b in new),
                       -sum(r['screens'][name]['reverse_4'] for r in rows)]
    return dict(options=options,selected=max(options,key=options.get))
