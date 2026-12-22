"""Bounded, one-half-second-at-a-time inference from the upstream processed signals."""
from collections import deque
import numpy as np
from aihub71420.glide import Glide
from .signature import HORIZON,TOP,profile,pick,pair_features
from .train import SPLITS
from .merge import HISTORY,align,proposal


class Live:
    def __init__(self,bank,models,arm='route'):
        if arm not in (*SPLITS,'combined'):
            raise ValueError('Learned arm required')
        self.bank=bank
        self.models=models
        self.arm=arm
        self.keys=SPLITS if arm=='combined' else (arm,)
        self.cached=None
        self.hist=deque(maxlen=HORIZON)
        self.matches=deque(maxlen=1+int(HISTORY[-1]))
        self.display=Glide()

    def current(self,x):
        # Cache the reference embeddings on this floor. Only score the requested model.
        level=x['floor'][0]
        out={key:np.zeros((1,TOP),'f4') for key in self.keys}
        out['z']=np.zeros((1,TOP),complex)
        if not x['ready'][0]:
            return out
        if self.cached is None or level!=self.cached[0]:
            rows=np.flatnonzero((self.bank['floor']==level)&self.bank['ready'])
            self.cached=level,rows,np.ascontiguousarray(self.bank['emb'][rows].T,dtype=np.float64)
        _,rows,ref=self.cached
        count=min(TOP,len(rows))
        if not count:
            return out
        score=np.round(x['emb'][0].astype(np.float64)@ref,4)
        chosen=np.argpartition(-score,count-1)[:count]
        best=chosen[np.argsort(-score[chosen],kind='stable')]
        ix=np.zeros((1,TOP),int)
        ix[0,:count]=rows[best]
        sim=np.zeros((1,TOP),'f4')
        sim[0,:count]=score[best]
        feats,ok=pair_features(x,self.bank,ix,sim,np.arange(TOP)[None]<count)
        if ok.any():
            out['z']=self.bank['z'][ix]
            for key in self.keys:
                out[key][ok]=self.models[key].predict(feats[ok]).clip(0.,1.)
        return out

    def step(self,v,level,mag,valid,screen,active,source_floor,take,goal):
        # v and level come from the upstream inertial, GNSS and floor estimate.
        self.hist.append((v,level,np.array(mag,copy=True),bool(valid)))
        x=profile(*(np.array(c) for c in zip(*self.hist)))
        current=self.current(pick(x,slice(-1,None)))
        self.matches.append(dict(**current,v=np.array([v]),level=np.array([level])))
        p={k:np.concatenate([r[k] for r in self.matches]) for k in self.matches[-1]}
        a=align(p,self.arm)
        last={k:t[-1:] for k,t in a.items()}
        w=dict(screen=np.array([screen]),level=np.array([source_floor]),goal=np.array([goal]),
               take=np.array([take],bool))
        move=proposal(w,last)[0]
        z=complex(*screen[:2])+move
        return self.display.update(screen,active,z,.34 if abs(move)>1.e-6 else 0.,
                                   take or source_floor!=screen[2])
