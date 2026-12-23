"""Online and batched candidate decisions. No target station, truth or clock inputs."""
from collections import deque
import numpy as np
from route_transfer.online import cap,dot
from . import history

METHODS=('prior','smooth_only','support','learned','direct')


def choose(models,points,ok,feat):
    if not ok[:,0].all():
        raise ValueError('Expected available baseline')
    x=feat[ok]
    expected,gain=[model.predict(x) for model in models]
    a,b=np.zeros_like(feat[:,:,0]),np.zeros_like(feat[:,:,0])
    a[ok],b[ok]=expected,gain
    power=feat[:,:,1]
    span=feat[:,:,5]
    strength=feat[:,:,4]
    gap=abs(points-points[:,:1])
    improve=.52*(a-a[:,:1])+.48*b
    cost=.025+.045*np.minimum(gap/16.,1.)
    # A sequence of supporting observations is required even for large absolute probability.
    enough=ok&(span>=2.)&(strength>=3.)&(gap>.25)
    learned=np.where(enough,improve-cost,-1.)
    learned[:,0]=0.
    support=np.where(enough&(power>=.95),power/(1.+(gap/18.)**2),0.)
    support[:,0]=np.maximum(.90,power[:,0]*1.1)
    out={}
    for name,merit in [('learned',learned),('support',support)]:
        k=merit.argmax(1)
        rows=np.arange(len(k))
        point=points[rows,k]
        if name=='learned':
            fraction=np.clip(.44+1.8*merit[rows,k],.44,.95)
        else:
            fraction=np.full(len(k),.6)
        out[name]=(point,fraction,k)
    return out


class Screen:
    def __init__(self):
        self.level=self.shown=None
        self.offset=self.move=0j

    def update(self,base,level,v,target,fraction):
        if not np.isfinite([base,level,v,target,fraction]).all() or not 0.<=fraction<=1.:
            raise ValueError('Invalid screen observation')
        if self.shown is None:
            self.shown=base
            self.level=level
            return base
        if self.level!=level:
            self.offset=self.move=0j
            self.level=level
        requested=cap(target-base,25.)*fraction
        self.offset+=cap(.30*(requested-self.offset),.84)
        shift=base+self.offset-self.shown
        if abs(v)>.12:
            axis=v/abs(v)
            shift-=.65*min(0.,dot(shift,axis))*axis
        if (dot(self.move,shift)<-.5*abs(self.move)*abs(shift) and
                (abs(v)<.1 or dot(shift,v)<.5*abs(shift)*abs(v))):
            shift=.35*shift+.30*self.move
        self.move=cap(shift,1.5)
        self.shown+=self.move
        return self.shown


def rerank(a,models):
    state=history.tracks(a)
    n=len(a['t'])
    if (len(a['base'])!=n or not np.isfinite(a['t']).all() or
            np.any(abs(np.diff(a['t'])-.5)>1.e-6)):
        raise ValueError('Invalid sample clock')
    views={k:a['base'].copy() for k in METHODS}
    timers={k:Screen() for k in ('support','learned')}
    rank={k:np.zeros(n,int) for k in timers}
    pool=np.full((n,history.SEEDS),complex(np.nan,np.nan))
    plain=Screen()
    for j in range(n):
        x=state['x'][j]
        s=plain.update(x,a['base'][j,2],a['v'][j],x,0.)
        views['smooth_only'][j,:2]=s.real,s.imag
    for start in range(0,n,192):
        index=np.arange(start,min(start+192,n))
        points,ok,x=history.features(state,index)
        choice=choose(models,points,ok,x)
        pool[index]=np.where(ok,points,complex(np.nan,np.nan))
        for mode,(p,frac,indices) in choice.items():
            rank[mode][index]=indices
            if mode=='learned':
                views['direct'][index,0]=p.real
                views['direct'][index,1]=p.imag
            for j,target,fraction in zip(index,p,frac,strict=True):
                z=timers[mode].update(state['x'][j],a['base'][j,2],a['v'][j],target,fraction)
                views[mode][j,:2]=z.real,z.imag
    return views,rank,pool


class Tracker:
    """Consume exactly one already-extracted 500 ms frame, including its 8 peak proposals."""
    def __init__(self,models):
        self.models=models
        # A 12 s voting horizon and 30 s elapsed-floor feature are both required.
        self.frames=deque(maxlen=61)
        self.u=0j
        self.d=0.
        self.screen=Screen()
        self.last=None

    def tick(self,t,base,step,z,q):
        base,z,q=np.asarray(base,float),np.asarray(z,complex),np.asarray(q,float)
        if (base.shape!=(3,) or z.shape!=q.shape or z.shape!=(history.K,) or
                not np.isscalar(t) or not np.isscalar(step) or not np.isfinite([t,step]).all()
                or not np.isfinite(base).all() or not np.isfinite(q).all() or (q<0.).any()
                or (q>1.00001).any() or not np.isfinite(z[q>0]).all()
                or (self.last is not None and abs(t-self.last-.5)>1.e-6)):
            raise ValueError('Missing or unsynchronized inputs')
        # Preserve accumulation order when the window slides, including near branch thresholds.
        self.u+=np.complex128(step)
        self.d+=np.abs(np.complex128(step))
        self.frames.append((base.copy(),step,z.copy(),q.copy(),self.u,self.d))
        self.last=t
        keys=('base','v','z','q','u','d')
        a={k:np.array(values) for k,values in zip(keys,zip(*self.frames,strict=True),strict=True)}
        state=history.tracks(a)
        state.update(u=a['u'],d=a['d'])
        spec=history.features(state,np.array([len(self.frames)-1]))
        p,f,k=choose(self.models,*spec)['learned']
        x=self.screen.update(complex(*base[:2]),base[2],step,p[0],f[0])
        return x,k[0]
