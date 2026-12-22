"""Online implementation using 49 first-stage observations and 24 residuals."""
from collections import deque
import numpy as np
from .model import LAGS, WIDTHS, adjust


class Calibrator:
    def __init__(self,points,beta):
        if (points.ndim!=2 or points.shape[1]!=3 or len(points)==0 or
                not np.isfinite(points).all() or np.shape(beta)!=(16,) or not np.isfinite(beta).all()):
            raise ValueError('Invalid calibration parameters')
        self.xy = points[:,0]+1j*points[:,1]
        self.level = points[:,2]
        self.beta = np.asarray(beta)
        self.last = None
        self.clear()

    def clear(self):
        self.chords = deque(maxlen=max(LAGS)+1)
        self.residuals = deque(maxlen=max(WIDTHS))
        self.floor = None
        self.path = 0j

    def step(self,t,level,v,excluded,p):
        if (not np.isfinite(t) or not np.isfinite(v) or p.shape!=self.xy.shape
                or (self.last is not None and abs(t-self.last-.5)>1.e-4)
                or not np.isfinite(p).all() or np.any(p<0.) or not isinstance(excluded,(bool,np.bool_))):
            raise ValueError('Expected consecutive half-second observations')
        self.last = t
        if not np.isfinite(level) or excluded:
            self.clear()
            return dict(yaw=v,stride=v,joint=v)
        if self.floor!=level:self.clear()
        self.floor = level
        self.path += v
        mass = p*(self.level==level)
        ix = np.argsort(-mass,kind='stable')[:6]
        z,w = self.xy[ix],mass[ix]
        self.chords.append((self.path,z,w))
        terms = np.zeros((len(LAGS),3))
        for k,lag in enumerate(LAGS):
            if lag>=len(self.chords):break
            path,old,prob = self.chords[-1-lag]
            move = self.path-path
            if abs(move)<3.:continue
            chord = z[:,None]-old[None,:]
            ratio = chord/move
            angle = np.angle(ratio)
            ok = (abs(ratio)>.5)&(abs(ratio)<1.6)&(abs(angle)<np.pi/3.)
            weight = w[:,None]*prob[None,:]*ok*np.exp(-.5*(abs(chord-move)/(3.+.18*abs(move)))**2)
            terms[k]=weight.sum(),(angle*weight).sum(),(np.log(abs(ratio).clip(.5,1.6))*weight).sum()
        self.residuals.append(terms)
        history = np.asarray(self.residuals)
        features = np.zeros((1,2,len(LAGS)*len(WIDTHS)))
        for j,width in enumerate(WIDTHS):
            total = history[-width:].sum(0)
            features[0,:,j::len(WIDTHS)] = (total[:,1:]/(.02*width+total[:,:1])).T
        out = adjust(np.array([v]),features,self.beta)
        return {k:z[0] for k,z in out.items()}
