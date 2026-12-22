"""Causal add-on for a single handset. One half-second tick per call."""
import numpy as np
from map_motion import motion
from . import align, rank, policy


class Tracker:
    def __init__(self,bank,angle,stride,net,method):
        if method not in policy.METHODS:
            raise ValueError('Unknown tracking method')
        self.method=method
        self.net=net
        self.relative=motion.Motion(angle,np.array([1.,0.,0.,0.,0.]))
        self.walk=motion.Motion(angle,stride)
        self.search=align.Stream(bank,method!='scalar')
        self.state=rank.Track(method in ('rotate','stale'))
        self.display=rank.Display(method=='stale')

    def tick(self,prior,age,heading,velocity,turn,rise,vertical,horizontal):
        if age<0 or np.isnan(age) or not np.isfinite(prior).all():
            raise ValueError('Clock or initial tracking error')
        if self.method=='prior':
            return prior
        f=prior[2]
        step=self.relative.tick(heading,heading,turn,0.)[0]
        advance=.5*sum(self.walk.tick(heading,velocity,turn,rise))
        pairs=self.search.tick(f,vertical,horizontal,step)
        z=np.array([p for p,_ in pairs],complex)
        # The batch matcher serialises all descriptor values at float32.
        x=np.array([feat for _,feat in pairs],dtype='f').reshape(len(pairs),18)
        if self.method in ('scalar','vector'):
            q=np.clip((x[:,0]-.36)/2.35,0.,1.)
        else:
            q=rank.rate(self.net,x)
        pos,confidence=self.state.tick(f,advance,z,q)
        return self.display.tick(prior,age,pos,confidence)
