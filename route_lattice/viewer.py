"""Streaming overlay from causal observations. No destination or reference sequence accepted."""
import numpy as np
from level_evidence.continuity.evidence import local_support,similarity
from signal_path.survey import encode
from .bank import KEYS,Tracker
from .joint import LocalMix
from .live import Live
from .level import DisplayFloor

OPTIONS=('ramp','fade','strong')


class RampBank(Tracker):
    def __init__(self,policy):
        super().__init__()
        self.mixer=LocalMix()
        self.which=OPTIONS.index(policy)

    def step(self,level,v,base,z,w):
        row=list(super().step(level,v,base,z,w))
        choices=self.mixer.step(level,base,row[KEYS.index('memory')],not w.any())
        row[KEYS.index('near')]=choices[self.which]
        return tuple(row)


class PathView:
    """Optional surveyed three-level branch for a pressure-free, radio-enabled deployment."""
    def __init__(self,*,t0,start,pressure,points,atlas,net,policy,transitions=None):
        if policy not in ('near',*OPTIONS):raise ValueError('Unknown policy')
        if transitions is not None and (pressure or set(atlas.data['pts'][:,2])!={0.,1.,2.}):
            raise ValueError('Floor evidence needs the registered three-level configuration')
        self.xy=Live(t0,start,pressure,points,atlas,net,'near')
        if policy!='near':self.xy.bank=RampBank(policy)
        self.decoder=None if transitions is None else DisplayFloor(transitions)

    def step(self,*,t,prior,v,base,p,take,radio,packet,field,mag,vertical=None):
        if (vertical is None)!=(self.decoder is None):raise ValueError('Unexpected floor profile')
        view=self.xy.step(t,prior,v,base,p,take,radio,packet,field,mag)
        if self.decoder is None:return view
        # These scores are recomputed at the proposed screen, never at the survey answer.
        wifi,ready=encode(np.stack(self.xy.packets))
        obs=dict(radio=ready[-1:],wifi=wifi[-1:],field=field[None],mag=np.array([mag]))
        area=local_support(view[None],self.xy.points,p[None])[0]
        signals,magnets=similarity(view[None],self.xy.atlas.data,obs)
        step,valid,pending,motion,mass=vertical
        view[2]=self.decoder.step(view,step,valid,pending,motion,signals[0],area,magnets[0],mass)
        return view
