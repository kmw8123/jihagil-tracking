"""Try accepting strongly supported local targets sooner, especially at a new landing."""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from corridor_bank.controller import Controller
from walking_signal.screen import Screen
from stable_level.display import FloorDisplay
from gap_recovery.model import reliability
from .prepare import cache,load,save,score,jobs,MODES,HERE,ROOT,checksum,verify
from .online import frames
from .validate import summary


class Local:
    """A short memory of transported offsets, with optional evidence for resuming immediately."""
    def __init__(self,t0,ref,pressure,policy):
        if policy not in ('selective','new_floor','local','together'):raise ValueError('Bad mode')
        self.rate=Controller(t0,ref,'adaptive')
        self.screen=Screen(t0,ref)
        self.floor=FloorDisplay(pressure)
        self.policy=policy
        self.elapsed=0
        self.on_floor=None
        self.offset=deque(maxlen=12)
        self.wifi=deque(maxlen=24)
        self.net=0j
        self.recent=deque(maxlen=4)
        self.now=t0
        self.skip=False

    def step(self,t,level,v,target,radio,support):
        if (not np.isfinite(t) or abs(t-self.now-.5)>.0001 or not np.isfinite(v) or
            not np.isfinite(support) or not 0.<=support<=1. or
            not isinstance(radio,(bool,np.bool_)) or
            (np.isfinite(level) and not np.isfinite(target))):
            raise ValueError('Expected finite observations')
        self.wifi.append(radio)
        self.now=t
        self.skip=False
        if level!=self.on_floor or not np.isfinite(level):
            self.offset.clear()
            self.recent.clear()
            self.net=0j
            self.elapsed=0 if self.on_floor is not None and np.isfinite(self.on_floor) else 1000
            self.on_floor=level
        if np.isfinite(level):
            self.elapsed+=1
            self.recent.append(support>=.10)
            self.net+=v
            delta=target-self.net
            self.offset.append(delta)
            strong=self.recent[-1] and sum(self.recent)>=2
            landing=self.elapsed<=24
            release={'selective':False,'local':strong,'new_floor':landing,
                     'together':landing and strong}[self.policy]
            expected=self.rate.pos+v
            error=target-expected
            if not release and 2*sum(self.wifi)<len(self.wifi) and abs(error)>5.:
                required=min(12,2+int(abs(error)/4.))
                if radio:required=max(2,required//2)
                held=0
                for k in reversed(self.offset):
                    if abs(delta-k)>4.:break
                    held+=1
                if held<required:
                    target=expected+error*(.16/abs(error))
                    self.skip=True
        state=self.rate.step(t,v,level,target)
        return self.floor.screen(self.screen.step(t,v,state))


def execute(d):
    levels=np.where(np.isfinite(d['prior']).all(1),d['prior'][:,2],np.nan)
    q=reliability(d['pts'],d['p'],levels,d['z'])
    paths={'prior':d['view']}
    for policy in ('selective','new_floor','local','together'):
        nav=Local(d['start'][0],d['ref'].item(),bool(d['pressure']),policy)
        args=zip(d['t'],levels,d['active'],d['z'],d['radio'],q,strict=True)
        paths[policy]=np.stack([nav.step(*a) for a in args])
        np.testing.assert_array_equal(paths[policy][:,2],d['view'][:,2])
    return paths


def output(job,mode):
    path=cache(job,mode)
    return path.with_name(path.stem+'-landing.npz')


def one(job):
    out={}
    for mode in MODES:
        d=load(cache(job,mode))
        paths=execute(d)
        a=load(frames(job,mode))['selective']
        np.testing.assert_allclose(a,paths['selective'],rtol=0.,atol=.0001)
        save(output(job,mode),**paths)
        out[mode]=score(job,d,paths)
    return out


def lock():
    return {k:checksum(ROOT/k) for k in ('gap_control/landing.py','gap_control/PHASE4.md',
         'gap_control/online_lock.json','gap_control/online.json','gap_recovery/model.py',
         'gap_recovery/validation.json')}


if __name__=='__main__':
    verify(HERE/'landing_lock.json',lock())
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=list(pool.map(one,jobs()))
    verify(HERE/'landing.json',summary(rows))
