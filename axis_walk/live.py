"""One-frame fusion with the precomputed prior and masked sensor inputs."""
import numpy as np
from map_motion import motion
from . import particles, combine


class Tracker:
    def __init__(self,geo,start,plan,stride,view,coef,seed=4511):
        self.model=motion.Motion(geo.angle,stride)
        self.state=particles.Cloud(geo,start,plan,seed)
        self.support=combine.Support()
        self.display=combine.Display(view,coef) if view!='prior' else None

    def tick(self,base,age,raw,previous,turn,bearing,quality,rise,pressure,gps,anchor,w,wifi,weights):
        direction=bearing if abs(bearing)>0 else previous
        step=.5*sum(self.model.tick(raw,direction,turn,rise))
        z,p=self.state.tick(base,age,step,turn,particles.unit(step),quality,rise,
                            pressure,gps,anchor,w,wifi,weights)
        feature=self.support.tick(base,z,p,step,age,rise,w)
        point=self.display.tick(base,z[0],step,feature) if self.display else base
        return point,z,p
