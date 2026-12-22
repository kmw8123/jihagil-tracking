"""Streaming survey fusion for a known site. No reference sequence or destination accepted."""
from collections import deque
import numpy as np
from route_lattice.viewer import PathView
from .fingerprint import series,query,features,HISTORY,LAGS
from .train import infer
from .join import Joint,target,OPTIONS


class Search:
    """Hold just enough observations for a fresh match and its past motion agreement."""
    def __init__(self,survey,net):
        self.survey=survey
        self.net=net
        self.samples=deque(maxlen=HISTORY)
        self.hits=deque(maxlen=int(LAGS[-1])+1)
        self.history=deque(maxlen=24)
        self.by_floor={}
        for f in np.unique(survey['floor']):
            ix=survey['floor']==f
            self.by_floor[f]={k:a[ix] for k,a in survey.items() if k!='keys'}
        self.empty={k:a[:0] for k,a in survey.items() if k!='keys'}

    def observe(self,v,prior,field,mag,packet,take):
        if (not np.isfinite(v) or np.shape(prior)!=(3,) or np.shape(field)!=(3,) or
            np.shape(packet)!=self.survey['keys'].shape or not np.isfinite(field).all() or
            not np.isfinite(packet).all() or (np.asarray(packet)<0).any()):
            raise ValueError('Bad survey sample')
        self.samples.append((v,np.array(field,'f4'),mag,np.array(packet,'f4')))
        x=series(*map(np.asarray,zip(*self.samples)))
        f=prior[2] if np.isfinite(prior).all() else np.nan
        # Query the current survey floor only. The query also applies a level mask.
        hit=query(self.by_floor.get(f,self.empty),{k:a[-1:] for k,a in x.items()},np.array([f]))
        self.hits.append((f,v,complex(*prior[:2]),hit))
        levels,moves,prior_z,rows=zip(*self.hits)
        score=np.zeros(hit['mask'].shape[1],'f4')
        if hit['mask'].any() and not take:
            answers={k:np.concatenate([r[k] for r in rows]) for k in hit}
            _,ok,desc=features(answers,np.array([len(self.hits)-1]),np.array(levels),
                               np.array(moves),np.array(prior_z))
            score=infer(desc,ok,self.net)[0]
        self.point=hit['z'][0]
        self.score=score
        self.skip=take

    def fix(self,level,v,base,radio):
        self.history.append((level,v,base,radio,self.skip,self.point,self.score))
        floor,vel,z,heard,skip,x,w=map(np.asarray,zip(*self.history))
        d=dict(prior=np.c_[np.zeros((len(z),2)),floor],active=vel,radio=heard,take=skip)
        return target(d,z,dict(z=x,w=w))[-1]


class Display:
    def __init__(self,tracker,search,t0,start,pressure,choice):
        if choice not in OPTIONS:raise ValueError('Unsupported policy')
        self.tracker=tracker
        self.search=search
        self.choice=choice
        self.joint=Joint(t0,start,pressure,(choice,))

    def step(self,t,level,v,z,radio):
        s=self.search
        self.target=s.fix(level,v,z,radio)
        return self.joint.step(t,level,v,self.target,radio,s.skip,self.tracker.location,
                               self.tracker.weight,s.point,s.score)[self.choice]


class Walk:
    """Augment the previous tracking pipeline using the first 192 surveyed Wi-Fi slots."""
    def __init__(self,*,t0,start,pressure,points,atlas,net,survey,match,choice,transitions=None):
        self.n=len(survey['keys'])
        if not np.array_equal(atlas.data['keys'][:self.n],survey['keys']):
            raise ValueError('Wrong signal registry')
        self.view=PathView(t0=t0,start=start,pressure=pressure,points=points,
                           atlas=atlas,net=net,policy='ramp',transitions=transitions)
        self.search=Search(survey,match)
        self.view.xy.screen=Display(self.view.xy,self.search,t0,start,pressure,choice)

    def step(self,*,t,prior,v,base,p,take,radio,packet,field,mag,vertical=None):
        if (not np.isfinite(t) or abs(t-self.view.xy.time-.5)>1.e-4
            or (vertical is None)!=(self.view.decoder is None)):
            raise ValueError('Invalid clock or vertical profile')
        self.search.observe(v,prior,field,mag,packet[:self.n],take)
        return self.view.step(t=t,prior=prior,v=v,base=base,p=p,take=take,radio=radio,
                              packet=packet,field=field,mag=mag,vertical=vertical)
