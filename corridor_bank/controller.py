"""Post-fusion navigation rate control. No timing or locations of validation marks."""
import numpy as np
import json
from collections import deque
from .prepare import jobs,load,local,HERE,ROOT,verify,checksum
from .validate import score,evaluate,tracks
from .combined import models
from walking_signal.screen import smooth


class Controller:
    """Adjust toward an innovation only when support persists through consecutive ticks."""
    def __init__(self,start,ref,policy):
        if policy not in ('direct','adaptive','fast','normal'):raise ValueError('Unknown policy')
        self.policy=policy
        self.pos=complex(ref)
        self.t=float(start)
        self.level=None
        self.errors=deque(maxlen=3)

    def step(self,t,delta,level,target):
        dt=t-self.t
        if not np.isfinite(dt) or dt<=0 or not np.isfinite(delta):raise ValueError('Invalid tick')
        if not np.isfinite(level) or not np.isfinite(target):
            self.errors.clear()
            self.level=None
            return np.full(3,np.nan)
        if self.level!=level:self.errors.clear()
        self.level=level
        self.t=t
        error=target-(self.pos+delta)
        self.errors.append(error)
        gain=.75/(1.+abs(error)/5.)
        if self.policy=='direct':gain=1.
        if self.policy=='fast':gain=.95/(1.+abs(error)/10.)
        if self.policy=='adaptive' and len(self.errors)==3:
            length=sum(map(abs,self.errors))
            # Repeated disagreement on one side, not isolated sudden jumps.
            if length>3. and abs(sum(self.errors))>.9*length:gain=max(gain,.9)
        step=delta+gain*error
        self.pos+=step*min(1.,3.*dt/max(abs(step),1.e-9))
        return np.array([self.pos.real,self.pos.imag,level])


def steer(q,target,policy):
    c=Controller(q['start'][0],q['ref'].item(),policy)
    valid=np.isfinite(q['prior']).all(1)
    levels=np.where(valid,q['prior'][:,2],np.nan)
    return np.stack([c.step(*a) for a in zip(q['t'],q['v'],levels,target,strict=True)])


def one(job):
    d=load(local(job))
    r=load(local(job,'refine'))
    e=dict(d,**{k:r[k] for k in ('p','z','active','take')})
    target=models(job,e)['supported']
    q=dict(d,v=e['active'])
    paths=dict(prior=r['prior'],combined=r['combined'])
    for key in ('normal','direct','fast','adaptive'):
        frame=steer(q,target,key)
        view=smooth(q,frame)
        if key=='normal':np.testing.assert_allclose(view,r['combined'],rtol=0.,atol=1.e-6)
        else:paths[key]=view
        paths[key+'_internal']=frame
    return score(job,d,paths)


def lock():
    return {k:checksum(ROOT/k) for k in ('corridor_bank/controller.py','corridor_bank/DISPLAY.md',
            'corridor_bank/selection.json','corridor_bank/combined.json','walking_signal/screen.py')}


if __name__=='__main__':
    verify(HERE/'controller_lock.json',lock())
    result=evaluate(one)
    ref=json.loads((HERE/'combined.json').read_text('utf8'))
    for yr,s in result['scores'].items():
        assert s['combined']==ref['scores'][yr]['combined']
    verify(HERE/'controller.json',result)
