"""Independent survey/model raster, X right and -Z up in the plan view."""
from dataclasses import dataclass
import numpy as np
from scipy import ndimage

BEARINGS=32
UNIT=np.exp(2j*np.pi*np.arange(BEARINGS)/BEARINGS)

@dataclass
class Plan:
    floor:str
    x0:float
    z0:float
    pitch:float
    clear:np.ndarray
    structure:np.ndarray

    @classmethod
    def build(cls,level,x,z,p,walk,wall):
        if walk.ndim!=2 or walk.shape!=wall.shape or not (.05<=p<=.5):
            raise ValueError("Inconsistent raster")
        # Small mesh cracks must not spawn fictitious secondary passages.
        mask=ndimage.binary_closing(walk,structure=np.ones((3,3))) & ~wall
        distance=ndimage.distance_transform_edt(mask)*p
        known=ndimage.maximum_filter(wall,size=3)
        return cls(level,float(x),float(z),float(p),distance.astype("f"),known)

    def sample(self,z,wall=False):
        # Map edges and holes have no supporting floor. They never imply a wall.
        r=np.rint((-z.imag-self.z0)/self.pitch).astype(np.int32)
        c=np.rint((z.real-self.x0)/self.pitch).astype(np.int32)
        a=self.structure if wall else self.clear
        valid=(r>=0)&(c>=0)&(r<a.shape[0])&(c<a.shape[1])
        return np.where(valid,a[np.where(valid,r,0),np.where(valid,c,0)],0)

    def branches(self,points,u,v):
        """Count angularly separate exits. A wide room is not a junction.
        Both observed arms must fit distinct outgoing openings at one radius.
        """
        count=np.zeros(len(points),bool)
        for rad in (4.,6.,8.):
            # Calling code has already checked the observed elbow and local width.
            active=np.flatnonzero(~count)
            if not len(active):
                break
            ray=UNIT[:,None]*np.arange(.6,rad+.01,.3)
            views=(self.sample(points[active,None,None]+ray[None,:,:])>=.23).all(axis=2)
            # Fill one-ray holes and remove one-ray spikes on the circular profile.
            views=views | (np.roll(views,1,axis=1)&np.roll(views,-1,axis=1))
            views &= np.roll(views,1,axis=1)|np.roll(views,-1,axis=1)
            starts=views & ~np.roll(views,1,axis=1)
            possible=np.flatnonzero(starts.sum(1)>=3)
            if not len(possible):
                continue
            profile=views[possible]
            indices=starts[possible].cumsum(1)%starts[possible].sum(1)[:,None]
            def arm(direction):
                near=(UNIT/direction).real
                eligible=profile & (near>=np.cos(np.deg2rad(27)))
                return np.where(eligible.any(1),indices[np.arange(len(profile)),
                                np.argmax(near*eligible,axis=1)],-1)
            a,b=arm(-u),arm(v)
            count[active[possible]]=(a>=0)&(b>=0)&(a!=b)
        return count

    def wall_distance(self,points,u):
        # A wall must be a positive observed structure on adjacent parallel
        # rays. Isolated points or missing tiles do not block the forward path.
        offsets=np.arange(.2,4.21,.15)
        pos=points[:,None]+offsets*u
        r=self.sample(pos,True)>0
        w=r & ((self.sample(pos+.42j*u,True)>0)|(self.sample(pos-.42j*u,True)>0))
        return np.where(w.any(1),offsets[w.argmax(1)],np.inf)

def load_plan(path):
    with np.load(path,allow_pickle=False) as d:
        levels=d["levels"].tolist()
        if len(set(levels))!=len(levels) or len(d["masks"])!=len(levels):
            raise ValueError("Level mapping")
        return {lev:Plan.build(lev,d["x0"].item(),d["z0"].item(),d["pitch"].item(),walk,wall)
                for lev,walk,wall in zip(levels,d["masks"],d["walls"],strict=True)}
