"""Bounded causal correction and floor display, one preprocessed half-second tick at a time."""
from collections import deque
import numpy as np
from route_vote.audit import state as history_state
from walking_signal.screen import Screen
from corridor_bank.controller import Controller
from corridor_bank.live import CorridorTracker
from stable_level.display import FloorDisplay
from .survey import encode
from .texture import features
from .sequence import Shift
from .correct import predict_block
from corridor_bank.network import infer


class PathDisplay:
    def __init__(self,t0,ref,pressure,points,atlas,nets,policy):
        if policy not in ('slight','half','smooth','partial','coherent','offset','jitter','mean'):
            raise ValueError('Unknown policy')
        self.policy=policy
        self.atlas=atlas
        self.nets=nets
        self.pts=np.array(points,float,copy=True)
        self.last=float(t0)
        self.packets=deque(maxlen=4)
        self.frames=deque(maxlen=25)
        self.shift=Shift()
        self.floor=FloorDisplay(pressure)
        self.viewer=Screen(t0,ref)
        self.controller=Controller(t0,ref,'adaptive')

    def push(self,t,fused,delta,active,prior,p,take,packet,mag,ok):
        if not np.isfinite(t) or abs(t-self.last-.5)>1.e-4:raise ValueError('Unexpected time')
        packet=np.array(packet,'f4',copy=True)
        mag=np.array(mag,'f4',copy=True)
        prior=np.array(prior,float,copy=True)
        p=np.array(p,float,copy=True)
        valid=np.isfinite(prior).all()
        if (prior.shape!=(3,) or (valid and not np.isfinite(fused)) or
            not np.isfinite(delta) or not np.isfinite(active) or
            mag.shape!=(3,) or not np.isfinite(mag).all() or
            p.shape!=(len(self.pts),) or (p<0.).any() or not np.isfinite(p).all() or
            packet.shape!=(len(self.atlas.data['keys']),) or not np.isfinite(packet).all() or (packet<0.).any()):
            raise ValueError('Invalid frame')
        self.last=t
        self.packets.append(packet)
        r,ready=encode(np.stack(self.packets))
        cosine=self.atlas.data['wifi']@r[-1]
        self.frames.append((prior,p,delta,mag,bool(ok),ready[-1],cosine))
        level=prior[2] if valid else np.nan
        a=b=0j
        if valid and not take:
            path,prob,step,field,good,radio,sim=map(np.asarray,zip(*self.frames))
            s=history_state(dict(prior=path,v=step),self.pts,prob,4)
            s.update(cos=sim,highest=sim.max(1),obs=dict(field=field,mag=good,radio=radio))
            z,x=features(s,self.atlas,np.array([len(path)-1]),np.array([fused]))
            if self.policy in ('slight','half'):
                def candidate(name):
                    w=infer(x,np.ones(z.shape,bool),self.nets[name])
                    return (w*(z-z[:,:1])).sum(1)[0]
                a,b=candidate('augmented'),candidate('direct')
            else:
                a,b=(predict_block(x,z,self.nets[k])[0] for k in ('offset','jitter'))
        _,mean,consistent=self.shift.step(level,a,b,take)
        correction={'slight':.25*mean,'half':.5*mean,'smooth':mean,'partial':.5*mean,
                    'coherent':consistent,'offset':a,'jitter':b,'mean':.5*(a+b)}[self.policy]
        frame=self.controller.step(t,active,level,fused+correction)
        return self.floor.screen(self.viewer.step(t,active,frame))


class StationWalker(CorridorTracker):
    """Live adapter. Pass the additional survey vector in atlas column order."""
    def __init__(self,*,t0,ref,pressure,atlas,offset_models,policy,**kwargs):
        super().__init__(t0=t0,ref=ref,pressure=pressure,**kwargs)
        self.layer=PathDisplay(t0,ref,np.isfinite(pressure),self.base.pts,atlas,offset_models,policy)

    def target(self,state,delta,p,rescue):
        z,v=super().target(state,delta,p,rescue)
        self.adjusted=self.layer.push(self.t,z,delta,v,state,p,rescue[1],*self.extra)
        return z,v

    def step(self,t,state,v,x,ok,imu,turn,valid,pressure,mag_ok,event,fallback_event,atlas_event):
        evt=np.asarray(atlas_event,'f4')
        if evt.shape!=(len(self.layer.atlas.data['keys']),) or not np.isfinite(evt).all() or (evt<0).any():
            raise ValueError('Wrong survey input')
        self.extra=evt,np.asarray(x)[:3],mag_ok
        super().step(t,state,v,x,ok,imu,turn,valid,pressure,mag_ok,event,fallback_event)
        return self.adjusted.copy()
