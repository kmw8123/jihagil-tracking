"""Causal IPIN preprocessor from inertial track and relative phone fixes.

The portable filter recreates 2 Hz pace, quality and lag features before ranking.
There is no reference path, destination, floor or map argument.
"""
from functools import lru_cache
from types import SimpleNamespace
from pathlib import Path

import numpy as np
from scipy.signal import lfilter
from scipy.special import softmax, expit

from .kinematic import display
from map_core import forest


@lru_cache(None)
def load(name):
    with np.load(Path(__file__).parent / "weights" / (name + ".npz"), allow_pickle=False) as z:
        return dict(z)


def check(flag, msg):
    if not flag:
        raise ValueError(msg)


def points(z):
    return np.c_[z.real, z.imag]



GAINS=np.array([0.,.025,.07,.15,.30,.55,1.])
def previous_features(t,raw,obs):
    i=obs['index'];a=obs['acc'];z=obs['z']
    dt=np.diff(t[i],prepend=0.)
    u=raw[i];error=z-u
    wander=abs(np.diff(error,prepend=0j))
    dk=abs(np.diff(u,prepend=raw[0]))
    def smooth(signal,k=.22):
        return lfilter([k],[1.,k-1.],signal)/lfilter([k],[1.,k-1.],np.ones(len(signal)))
    bank=np.column_stack([lfilter([k],[1.,k-1.],error) for k in GAINS])
    ar=np.maximum(a,1.)
    local=abs(error-bank[:,3])
    F=np.c_[np.ones(len(i)),np.log(ar/5.),np.log1p(t[i]/30),np.log1p(dt/5),
            np.log1p(abs(error)/ar),np.log1p(local/ar),np.log1p(smooth(wander)/ar),
            np.log1p(wander/ar),np.log1p(abs(bank[:,2]-bank[:,5])/ar),
            np.log1p(dk/np.maximum(1.,dt)),np.log1p(smooth(dk)/4),
            np.log1p(np.arange(1,len(i)+1)/10),np.log1p(local/5.),np.log1p(smooth(local)/5)]
    return F,bank


GAIN = np.array([0.,.025,.07,.15,.30,.55,1.,.30,.55,1.,.15,.55])
N = len(GAIN)
DIM = 32

def features(t, raw, obs):
    i = obs['index']
    if not len(i):
        return np.zeros((0,DIM)), np.zeros((0,N),complex)
    check(i[0]>0 and np.all(np.diff(i)>0) and i[-1]<len(t), 'causal indices')
    base, bank = previous_features(t,raw,obs)
    pos = obs['z']
    u = raw[i]
    delta = pos-u
    dz = np.diff(pos,prepend=raw[0])
    step = np.diff(u,prepend=raw[0])
    dt = np.diff(t[i],prepend=t[0])
    norm = np.log1p
    def avg(x,k=.2):
        return lfilter([k],[1.,k-1.],x)/lfilter([k],[1.,k-1.],np.ones(len(x)))
    def dot(x,y):
        return (x*y.conj()).real
    def align(x,y):
        return dot(x,y)/(abs(x)*abs(y)+.5)
    moving = abs(dz)>.05
    last_move = np.maximum.accumulate(np.where(moving,t[i],0.))
    age = t[i]-last_move
    proj = np.clip(dot(step,dz)/(abs(step)**2+.5),-3,3)
    k = np.maximum(0,np.arange(len(i))-4)
    v = u-u[k]
    w = pos-pos[k]
    short = u-raw[np.maximum(0,i-10)]
    long = u-raw[np.maximum(0,i-28)]
    extra = np.c_[norm(abs(dz)), norm(abs(dz)/dt), norm(age), avg(~moving),
        align(step,dz), avg(align(step,dz)), proj, avg(proj),
        norm(abs(v)), norm(abs(w)), align(v,w), norm(abs(v-w)),
        norm(abs(short)), norm(abs(long)), align(short,delta-bank[:,2]),
        norm(abs(delta-delta[0])), np.full(len(i),norm(abs(delta[0]))), norm(abs(pos-raw[0]))]
    x = np.column_stack((base,extra))
    check(x.shape[1]==DIM and np.isfinite(x).all(), 'invalid trust input')
    def ema(x,k):
        return lfilter([k],[1.,k-1.],x)
    proposals=np.c_[bank,ema(delta+short,.30),ema(delta+long*.65,.55),
                    delta+short,ema(delta-delta[0],.15),ema(delta-.5*delta[0],.55)]
    return x,proposals

def matrix(x,net):
    return np.clip((x-net['mean'])/net['sd'],-5.,5.)

def append(x):
    return np.column_stack((x,np.ones(len(x))))

def head(x,net):
    a = matrix(x,net)
    trust = expit(append(np.tanh(append(a)@net['qa']))@net['qb']).ravel()
    h = np.tanh(append(np.c_[a,(trust-.3)*4])@net['a'])
    y = append(h)@net['b']
    fast = softmax(y[:,:N],axis=1)
    slow = softmax(y[:,N:2*N],axis=1)
    half = .5+59.5*expit(y[:,-1])
    return trust,fast,slow,half

def diagnostics(t,raw,obs,net):
    x,m = features(t,raw,obs)
    trust,fast,slow,half = head(x,net)
    return dict(trust=trust, gain=fast@GAIN, half_life_s=half,
                quick=(m*fast).sum(1), stable=(m*slow).sum(1))

def predict(t,raw,obs,net):
    idx=obs['index']
    if not len(idx):return raw.copy()
    d=diagnostics(t,raw,obs,net)
    k=np.searchsorted(idx,np.arange(len(t)),side='right')-1
    use=k>=0
    j=k[use]
    keep=np.exp2(-(t[use]-t[idx[j]])/d['half_life_s'][j])
    path=raw.copy()
    path[use]+=keep*d['quick'][j]+(1-keep)*d['stable'][j]
    return path


def hard(t, raw, obs):
    """Point-in-time outputs. moving/stale per tick and frozen/keep per fix.

    A fixed-coordinate observation during net progression is suspect; discard
    that update, not the underlying history or any later independent update.
    A long gap flags uncertainty even if the person is standing still.
    """
    t = np.asarray(t, float)
    raw = np.asarray(raw, complex)
    i = np.asarray(obs["index"])
    z = np.asarray(obs["z"], complex)
    if not (t.ndim == i.ndim == 1 and t.size > 0 and t.shape == raw.shape
            and i.shape == z.shape and np.all(np.diff(t) > 0)
            and all(np.isfinite(x).all() for x in (t, raw, z))):
        raise ValueError("invalid or unordered samples")
    if i.size and (i.dtype.kind not in 'iu' or i[0] <= 0 or i[-1] >= t.size
                   or (i[1:] <= i[:-1]).any()):
        raise ValueError("fix indices must be strictly increasing after the start")
    i = i.astype(np.intp, copy=False)
    # Cumulative distance allows a turn or U-turn. Limit implausible bursts.
    steps = np.minimum(np.abs(np.diff(raw)), 3.0 * np.diff(t))
    path = np.r_[0., np.cumsum(steps)]
    left = t.searchsorted(t - 1.5, side="right") - 1
    left = np.maximum(left, 0)
    moving = path - path[left] > 0.32 * (t - t[left])
    frozen = np.zeros(i.size, bool)
    # An immediate revisit near the same spot after a loop is not stale.
    frozen[1:] = (moving[i[1:]] & (np.abs(np.diff(z)) <= .12)
                  & (np.abs(np.diff(raw[i])) >= .55))
    usable = i[~frozen]
    recent = np.zeros(t.size, dtype=np.intp)
    recent[usable] = usable
    np.maximum.accumulate(recent, out=recent)
    newest = np.zeros(t.size, dtype=np.intp)
    newest[i] = i
    np.maximum.accumulate(newest, out=newest)
    stale = ((newest > recent) | (t - t[recent] > 10.))
    return dict(moving=moving, frozen=frozen, keep=~frozen, stale=stale)


def still_features(t,raw,obs):
    i=np.asarray(obs['index'],int)
    z=np.asarray(obs['z'])
    if len(i)<2:return np.empty((0,9))
    u=np.diff(raw[i]);d=np.diff(z)
    v=abs(u);h=abs(d)
    x=np.r_[0.,np.cumsum(abs(np.diff(raw)))]
    dt=np.diff(t[i])
    speed=np.diff(x[i])/dt
    return np.c_[np.log(.025+h),np.log(.1+v),np.log(dt),np.log(.1+speed),
                 np.log(.05+h/(v+.1)),v/(.1+np.diff(x[i])),
                 (u*d.conj()).real/(v*h+.1),np.log1p(abs(d-u)),np.ones(len(d))]

def preliminary(t,raw,obs):
    h=hard(t,raw,obs)
    w,cut=np.array([-9.721907505703022, 7.732189339378192, 0.2074267549968086, 1.4941953335055722, 7.582449240688473, -1.4555946772105748, -0.37844815987997743, -0.3593465926107007, -0.44708672555173035]), 0.5
    i=obs['index']
    if len(i)>1:
        h['frozen'][1:]|=(expit(still_features(t,raw,obs)@w)>=cut)&h['moving'][i[1:]]
    h['keep']=~h['frozen']
    return {k:h[k] for k in ['frozen','keep','moving']}


def classify(t,raw,obs):
    x=preliminary(t,raw,obs)
    i=np.asarray(obs['index'],int)
    if len(i)>1:
        x['frozen'][1:] &= abs(np.diff(np.asarray(raw)[i]))>=.55
        x['keep']=~x['frozen']
    return x

def select(t,raw,obs):
    keep=classify(t,raw,obs)['keep']
    return {k:v[keep] for k,v in obs.items()}


def oldsteps(raw):
    """Regularize pace using recent walking increments, retaining heading changes."""
    delta=np.diff(raw,prepend=raw[0])
    v=abs(delta)
    active=v>.08
    def smooth(x):return lfilter([.067],[1.,-.933],x)
    speed=smooth(active*np.minimum(v,1.35))/np.maximum(smooth(active.astype(float)),1.e-5)
    blend=np.clip(.87-abs(speed-v)*.6,.3,.87)
    return np.where(active,delta*(1-blend+blend*speed/np.maximum(.001,v)),0j)


def pace_features(d):
    v=np.abs(d);moving=v>.08
    speed=np.clip(v,.07,1.48)
    x=[speed,np.log(speed),moving.astype(float)]
    for time in (2.,8.,28.):
        r=np.exp(-.5/time)
        def filt(a):return lfilter([1.-r],[1.,-r],a)
        denom=np.maximum(filt(moving.astype(float)),.0001)
        def avg(a):return filt(a*moving)/denom
        mean=avg(speed);sd=np.sqrt(np.maximum(0.,avg(speed**2)-mean**2))
        consistency=abs(avg(d/np.maximum(v,.04)))
        x.extend([mean,sd,speed-mean,np.log((speed+.08)/(mean+.08)),consistency,denom])
    return np.column_stack(x)

def design(x,m):
    u=np.clip((x-m['center'])/m['scale'],-4.,4.)
    return np.c_[np.ones(len(x)),u,np.tanh(u@m['w']+m['b'])]

def correction(d,m):
    v=np.abs(d)
    shift=design(pace_features(d),m)@m['coef']
    return np.where(v>.08,d*np.exp(np.clip(shift,-.65,.65)),0j)

def adjust(raw):
    m=load("pace")
    d=np.diff(raw,prepend=raw[0])
    return (1-m['alpha'])*oldsteps(raw)+m['alpha']*correction(d,m)


def measurements(d,i,z,acc,origin):
    if not len(i):return None
    x=np.cumsum(d)+origin
    t=i*.5
    obs=np.diff(z,prepend=origin)
    u=x[i]
    dt=np.diff(t,prepend=0)
    dv=np.diff(u,prepend=origin)
    def corr(a,b):return (a*b.conjugate()).real/(abs(a)*abs(b)+1.)
    def proj(a,b):return (a*b.conjugate()).real/(abs(b)+.1)
    def ema(y,r=.24):
        return lfilter([r],[1.,r-1],y)/lfilter([r],[1.,r-1],np.ones(len(i)))
    # Instantaneous, recent and slow device responses under the same inertial history.
    b=[acc,dt,abs(dv),abs(obs),corr(dv,obs),ema(corr(dv,obs)),ema(np.minimum(12,abs(obs-dv))),
        ema(abs(obs)<.05),ema(abs(obs)/np.maximum(1.,dt))]
    for k in (8,24,56):
        short=x[i]-x[np.maximum(0,i-k)]
        b.extend([abs(short),corr(short,obs),proj(u-z,short),ema(np.clip(proj(u-z,short),-30,30))])
    for alpha in (.055,.024):
        slow=lfilter([alpha],[1.,alpha-1],x-origin)+origin
        dy=np.diff(slow[i],prepend=origin)
        b.extend([corr(obs,dy),ema(corr(obs,dy)),ema(np.minimum(12,abs(obs-dy))-np.minimum(12,abs(obs-dv)))])
    for a in (2,5,10):
        h=np.maximum(0,np.arange(len(i))-a)
        w=z-z[h];v=u-u[h]
        b.extend([corr(w,v),abs(v),abs(w),proj(w-v,v)])
    return np.column_stack(b).astype('f')


class Response:
    def prob(self, x):
        m = load("response")
        trees = {"offsets": m["offset0"], "rows": m["tree0"],
                 "init": m["start0"].reshape(-1), "cols": len(m["mirror"])}
        return expit(forest(trees, x))

    def trust(self,b):
        i=np.flatnonzero(b[:,15]>0)
        if not len(i):return np.zeros(len(b))
        x=measurements(b[:,0]+1j*b[:,1],i,b[i,13]+1j*b[i,14],b[i,15],b[0,17]+1j*b[0,18])
        prob=self.prob(x)
        j=np.arange(len(b));k=np.maximum(0,np.searchsorted(i,j,side='right')-1)
        age=j-i[k]
        return np.where(age<0,0.,prob[k]*np.exp(-np.maximum(0.,age-20.)/45.))



def candidates(g,b):
    n=len(b)
    j=np.arange(n)
    d=b[:,0]+1j*b[:,1]
    z=g['xy'][b[:,9].astype(int)]
    anchor=np.maximum.accumulate(np.where(b[:,12]>0,j,0))
    speed=abs(d)
    along=np.cumsum(speed); integral=np.cumsum(d)
    # Convert fluctuations about the recent direction back into walked distance.
    t=np.maximum(j-5,anchor)
    mean=integral-integral[t]
    conf=abs(mean)/(along-along[t]+.01)
    motion=np.where(conf>.65,mean/np.maximum(abs(mean),1.e-5)*speed,d)
    m=np.cumsum(motion)
    delta=[]
    for window in (12,32,64,112):
        h=np.maximum(j-window,anchor)
        v=integral-integral[h]
        a=along-along[h]
        u=m-m[h]
        proj=z-z[h]
        # Estimate along-track displacement. Average the recent mapped and inertial
        # directions only when they agree, preserving turns when the marker is stuck.
        unit=v/np.maximum(.001,abs(v))
        forward=(proj*unit.conj()).real
        stable=np.clip((abs(v)/(a+.05)-.52)/.32,0,1)
        unit2=proj/np.maximum(.001,abs(proj))
        axis=unit+np.clip((forward-.3*a)/(.5*a+.01),0,1)*unit2
        axis/=np.maximum(.001,abs(axis))
        shortfall=a-forward
        smooth=((u-proj)*axis.conj()).real
        normal=(v-proj)
        delta.append(np.c_[stable*shortfall*axis,stable*np.maximum(0,shortfall)*axis,
            smooth*axis,normal,stable*(abs(v)*1.10-forward)*axis,stable*(a-abs(proj))*axis])
    return np.stack(delta,axis=1)


def stats(d,k):
    # Translation and rotation invariant. Distinguish rapid jitter from coherent curves.
    def window(v):
        s=np.cumsum(v)
        return s-s[np.maximum(np.arange(len(v))-k,0)]
    length=window(abs(d))
    turn=d*np.roll(d,1).conj();turn[0]=0
    active=abs(turn)>.0064
    a=turn/np.maximum(abs(turn),.001)
    n=np.maximum(window(active),1)
    jitter=window(np.where(active,1-a.real,0.))/n
    rotation=abs(window(np.where(active,a.imag,0.))/n)
    return np.c_[np.ones(len(d)),jitter,rotation,jitter**2,np.sqrt(jitter.clip(0))],length

def proposals(g,b,weights):
    c=candidates(g,b)
    d=b[:,0]+1j*b[:,1];N=len(b)
    z=g['xy'][b[:,9].astype(int)]
    j=np.arange(N);anchor=np.maximum.accumulate(np.where(b[:,12]>0,j,0))
    path=np.cumsum(d);length=np.cumsum(abs(d))
    drift=[];diff=[]
    for i,k in enumerate((12,32,64,112)):
        h=np.maximum(j-k,anchor)
        v=path-path[h];L=length-length[h]
        actual=z-z[h];u=v/np.maximum(abs(v),1.e-4)
        forward=(actual*u.conjugate()).real
        axis=u+actual/np.maximum(abs(actual),1.e-4)*np.clip((forward-.3*L)/(.5*L+.01),0,1)
        axis/=np.maximum(.001,abs(axis))
        mask=np.clip((abs(v)/(L+.05)-.52)/.32,0,1)
        x,_=stats(d,k)
        reduction=np.clip(x@weights,0.,.17)
        residual=abs(v)/(1.-reduction)-forward
        drift.append(mask*residual*axis)
        diff.append(mask*abs(v)*axis)
    # A zero intercept prevents displacement when there is no walk. Limit large corrections
    # when the inertial path points in a direction the graph does not support.
    p=.25*drift[1]+.55*drift[2]+.20*drift[3]
    inc=.25*diff[1]+.55*diff[2]+.20*diff[3]
    estimates={'local':.65*c[:,1,1], 'course':.64*p,
               'distance':.64*(p+.075*inc), 'short':.8*c[:,1,4],
               'blend':.7*(.45*c[:,1,4]+.55*c[:,2,4]),'long':.65*c[:,2,4]}
    return {k:x*np.minimum(1.,10./np.maximum(.01,abs(x))) for k,x in estimates.items()},z,g['floor'][b[:,9].astype(int)]


def alternatives(st,b,response,w):
    opts,z,f=proposals(st.g,b,w)
    prob=response.trust(b)
    d=b[:,0]+1j*b[:,1]
    j=np.arange(len(d))
    h=np.maximum(np.maximum.accumulate(np.where(b[:,12]>0,j,0)),j-16)
    u=d.cumsum()
    v=u-u[h]
    forward=v/np.maximum(abs(v),.1)
    # Only correct forward on consistent motion. The secant along the corridor
    # is less sensitive to yaw noise than a single device heading.
    def positive(v):
        dot=(v*forward.conjugate()).real
        return np.where(dot>0,v,0j)
    strength=np.clip((prob-.22)/.60,0.,1.)
    anchored=positive(opts['long'])
    short=positive(opts['blend'])
    # A delay is most costly if the cloud has followed the lagging radio rather
    # than the moving pedestrian. Retain uncertainty after short radio gaps.
    delta=z-z[h]
    gap=abs(v)-(delta*forward.conjugate()).real
    motion=abs(v)/np.maximum(.1,np.cumsum(abs(d))-np.cumsum(abs(d))[h])
    correction=np.clip(.45*gap+.14*abs(v),0.,5.)*forward*np.clip((motion-.65)/.25,0,1)
    qs={'base':0.*z,'conditional':strength*opts['blend'],
        'forward':strength*anchored,'short':strength*short,
        'margin':strength*(anchored*.57+correction),
        'course':strength*(positive(opts['course'])*.65+correction),
        'cautious':strength*.65*short}
    return qs,z,f


def models():
    return load("trust"), Response(), [-0.027238295553529593, 0.2163393014340268, 0.05935995325070578, 0.0035600751572573844, 0.9909761739265468]


def stage8(t,raw,obs):
    net,response,weights=models()
    kept=select(t,raw,obs)
    d=adjust(raw)
    pdr=raw[0]+d.cumsum()
    z=display(predict(t,pdr,kept,net))
    b=np.zeros((len(t),20));b[:,:2]=points(d);b[:,9]=np.arange(len(t))
    ix=kept['index']
    b[ix,13:15]=points(kept['z']);b[ix,15]=kept['acc'];b[:,17:19]=points(raw)
    plane=SimpleNamespace(g={'xy':z,'floor':np.zeros(len(t))})
    estimates,_,_=alternatives(plane,b,response,weights)
    paths={'stage7':z,'forward':display(z+estimates['forward']),'margin':display(z+estimates['margin']),
        'stage6':display(predict(t,raw,kept,net))}
    return paths,kept,pdr,response.trust(b)
