"""Incremental path scorer with a 30 s buffer and optional learned IMU calibration."""
from collections import deque
import numpy as np
from corridor_bank.network import infer
from gap_control.adaptive import Navigator
from heading_support.stream import Calibrator
from route_vote.audit import state
from signal_path.survey import encode
from .path import BEAMS,TOP,MAXLEN,extract
from .bank import Tracker,KEYS


class Live:
    def __init__(self,t0,start,pressure,points,atlas,net,policy,beta=None):
        if policy not in KEYS or not np.isfinite(t0) or not np.isfinite(start):
            raise ValueError('Bad initialization')
        self.time=t0
        self.points=np.array(points,float,copy=True)
        if (self.points.shape!=(len(points),3) or len(points)<TOP or
                not np.isfinite(self.points).all()):raise ValueError('Bad grid')
        self.atlas=atlas
        self.net=net
        self.packets=deque(maxlen=4)
        self.rows=deque(maxlen=MAXLEN)
        self.bank=Tracker()
        self.policy=KEYS.index(policy)
        self.yaw=Calibrator(self.points,beta) if beta is not None else None
        self.screen=Navigator(t0,start,pressure,'selective')
        self.location=None
        self.weight=None

    def step(self,t,prior,v,base,p,take,radio,packet,field,mag):
        prior=np.array(prior,float,copy=True)
        field=np.array(field,'f4',copy=True)
        packet=np.array(packet,'f4',copy=True)
        p=np.array(p,float,copy=True)
        if (not np.isfinite(t) or abs(t-self.time-.5)>1.e-4 or not np.isfinite(v)
                or prior.shape!=(3,) or field.shape!=(3,) or not np.isfinite(field).all()
                or p.shape!=(len(self.points),) or not np.isfinite(p).all() or (p<0.).any()
                or packet.shape!=(len(self.atlas.data['keys']),) or not np.isfinite(packet).all()
                or (packet<0).any() or (np.isfinite(prior).all() and not np.isfinite(base))
                or not all(isinstance(k,(bool,np.bool_)) for k in (take,radio,mag))):
            raise ValueError('Bad frame')
        self.time=t
        level=prior[2] if np.isfinite(prior).all() else np.nan
        if self.yaw is not None:v=self.yaw.step(t,level,v,take,p)['yaw']
        self.packets.append(packet)
        wifi,ready=encode(np.stack(self.packets))
        a=self.atlas.data
        cos=a['wifi']@wifi[-1]
        local=np.where(a['pts'][:,2]==level,cos,0.)
        best=complex(*a['pts'][np.argmax(local),:2])
        self.rows.append((prior,v,p,cos,local.max(),best,ready[-1],field,mag))
        self.location=np.zeros(BEAMS,complex)
        self.weight=np.zeros(BEAMS,'f4')
        if np.isfinite(level) and not take:
            path,move,prob,sim,high,peak,available,observed,ok=map(np.asarray,zip(*self.rows))
            s=state(dict(prior=path,v=move),self.points,prob,TOP)
            s.update(cos=sim,high=high,best=peak,obs=dict(radio=available,field=observed,mag=ok))
            z,m,x=extract(s,self.atlas,np.array([len(path)-1]))
            self.location=z[0]
            self.weight=infer(x,m,self.net)[0]
        targets=self.bank.step(level,v,base,self.location,self.weight)
        return self.screen.step(t,level,v,targets[self.policy],radio)
