"""Online downstream positions from one live feature vector, one inertial step and map prior."""
from collections import deque
import numpy as np
from .fit import causal
from .smooth import powered,recent
from .local import local


class Grid:
    """Single-row sparse trees. Do not keep the sensor observations or a position history."""
    def __init__(self,asset):
        self.w,self.pts=asset
        self.end=np.cumsum(self.w['feature']<0)-1
        if len(self.pts)!=self.w['shape'][1]:raise ValueError('Wrong survey')
        self.width=len(self.w['keep'])

    def probability(self,x,ok):
        w=self.w
        if x.shape!=(self.width,) or not np.isfinite(x).all():raise ValueError('Bad signal vector')
        mass=np.zeros(len(self.pts))
        if not ok:return mass
        x=x[w['keep']].astype('f4')
        i=w['start']
        for _ in range(12):
            f=w['feature'][i]
            if (f<0).all():break
            branch=x[np.maximum(0,f)]>w['threshold'][i]
            i=np.where(f<0,i,np.where(branch,w['right'][i],w['left'][i]))
        if (w['feature'][i]>=0).any():raise ValueError('Unexpected tree')
        for k in self.end[i]:
            lo,hi=w['rowptr'][k:k+2]
            mass[w['cls'][lo:hi]]+=w['votes'][lo:hi]/len(i)
        return mass


class Walker:
    def __init__(self,*,t0,ref,model,static=None,emphasize=False):
        self.t=self.last=float(t0)
        self.pos={k:complex(ref) for k in ('cap','walk','recent')}
        self.grid=Grid(model)
        self.second=Grid(static) if static is not None else None
        if self.second is not None:
            np.testing.assert_array_equal(self.grid.pts,self.second.pts)
        self.emphasize=emphasize
        self.rows=deque(maxlen=61)
        self.last_targets=deque(maxlen=5)

    def step(self,t,prior,v,features,present,*,registered=True):
        if not np.isfinite(t) or abs(t-self.t-.5)>1.e-4:raise ValueError('Missing tick')
        state=np.asarray(prior,float)
        x=np.asarray(features,float)
        if state.shape!=(3,) or not np.isfinite(v):raise ValueError('Bad IMU state')
        if x.shape!=(self.grid.width-12,):raise ValueError('Unexpected features')
        history=np.array([q[1] for q in self.rows][-19:]+[v],complex)
        extra=causal(np.empty((len(history),0)),history,'combined')[-1]
        p=self.grid.probability(np.r_[x,extra],present)
        if self.second is not None:p=(p+self.second.probability(x,present))*.5
        if self.emphasize:p=powered(p)
        self.t=t
        self.rows.append((state.copy(),complex(v),p))
        q,a,prob=map(np.array,zip(*self.rows))
        d=dict(prior=q,v=a)
        z=local(d,self.grid.pts,prob,np.array([len(a)-1]))[0]
        if not registered:z=complex(*state[:2])
        self.last_targets.append(z)
        n=len(self.last_targets)
        r=recent(dict(prior=q[-n:],v=a[-n:]),np.array(self.last_targets))[-1]
        dest={'cap':z,'walk':z,'recent':r if registered else z}
        out={k:state.copy() for k in self.pos}
        if not np.isfinite(state).all():return out
        for k,goal in dest.items():
            old=self.pos[k]
            if k!='cap':
                estimate=old+v
                err=goal-estimate
                goal=estimate+.75/(1.+abs(err)/5.)*err
            delta=goal-old
            point=old+delta*min(1.,3.*(t-self.last)/max(abs(delta),1.e-9))
            self.pos[k]=point
            out[k][:2]=[point.real,point.imag]
        self.last=t
        return out
