"""Only arrived observations. The trigger cannot see landmarks, destinations or future ticks."""
from collections import Counter
import numpy as np
from horizon_policy import policy as hp
from corridor_return.outcomes import same
from map_filter.evaluate import require

MODES=('original','quiet','joined','both')


class Quiet:
    def __init__(self):
        self.run=0
        self.locked=False

    def observe(self,valid,risk):
        if valid:
            require(0.<=risk<=1.,'Missing risk on valid sample')
        self.run=self.run+1 if valid and risk<.5 else 0
        if self.run>=hp.H:
            self.locked=False
        return not self.locked

    def start(self):
        self.locked=True
        self.run=0


def replay(paths,frames,shadow,ranked,yaw,speed,risk,mode):
    require(mode in MODES and len(shadow)==len(frames)+1,'Input')
    trace=np.full((len(frames),2),np.nan)
    flags=np.zeros(len(frames),bool)
    stats=Counter(starts=0,affected=0,aborted=0,withheld=0,completed=0,truncated=0,
                  missingFrames=0,fast=0,disconnected=0)
    diag=Counter(repeated=0,notJoined=0,blockedQuiet=0,blockedJoin=0,blockedEither=0)
    state=shadow[0]
    queue=[]
    quiet=Quiet()
    anchor=None
    for i,(q,(target,score),theta,v,p) in enumerate(zip(frames,ranked,yaw,speed,risk,strict=True)):
        ready=quiet.observe(q.valid,p)
        cancel=bool(queue) and not hp.compatible(q,theta,anchor)
        if cancel:
            stats['aborted']+=1
            queue=[]
        if not q.valid:
            stats['missingFrames']+=1
            continue
        if q.moving:
            if not queue and not cancel and target is not None and score>0.:
                merged=same(state,shadow[i])
                wait=mode in ('quiet','both') and not ready
                split=mode in ('joined','both') and not merged
                if paths.move(state,shadow[i],0.)[1]>hp.STEP+1.e-7:
                    stats['withheld']+=1
                elif wait or split:
                    diag.update(blockedQuiet=int(wait),blockedJoin=int(split),blockedEither=1)
                else:
                    diag.update(repeated=int(not ready),notJoined=int(not merged))
                    anchor=theta
                    queue=hp.rollout(paths,target,theta,v)
                    quiet.start()
                    stats['starts']+=1
            next_pose=q.base
            if queue:
                flags[i]=True
                stats['affected']+=1
                next_pose=queue.pop(0)
                if not queue:
                    stats['completed']+=1
            state=hp.move(paths,state,next_pose)
        trace[i]=paths.position(*state)
    stats['truncated']=int(bool(queue))
    require(stats['starts']==stats['completed']+stats['aborted']+stats['truncated'],'Plans')
    return (trace,flags,stats),diag
