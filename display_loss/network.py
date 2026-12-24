"""A learned mixture of causal position corrections with a fixed zero option."""
import numpy as np
from scipy.special import expit
from . import screen,check
from .prepare import WIDTH

HIDDEN=12
SEED=714277
EPOCHS=7
NAMES=('w','b','head','intercept')


def init():
    rng=np.random.default_rng(SEED)
    return dict(w=rng.normal(0.,.16,(WIDTH,HIDDEN)),b=np.zeros(HIDDEN),
                head=rng.normal(0.,.035,HIDDEN),intercept=np.array([-2.1]))


def forward(net,w):
    row=w['row']
    vec=w['vec']
    n=len(w['t'])
    h=np.tanh(w['x']@net['w']+net['b'])
    logits=h@net['head']+net['intercept'][0]
    count=np.bincount(row,minlength=n)
    weight=np.exp(logits)/count[row]
    denom=1.+np.bincount(row,weights=weight,minlength=n)
    prob=weight/denom[row]
    shift=np.bincount(row,weights=prob*vec.real,minlength=n)+1j*np.bincount(
        row,weights=prob*vec.imag,minlength=n)
    return shift,(h,prob)


def unpack(w):
    return w['base'][:,0]+1j*w['base'][:,1]


def infer(net,w,strength=1.,memory=True):
    base=unpack(w)
    shift,_=forward(net,w)
    return display(w,base,shift,strength,memory)


def display(w,base,shift,strength,memory=True):
    if not strength:
        return w['base'].copy()
    z,_=screen.scan(base,w['reset'],shift*strength,remember=memory)
    x=w['base'].copy()
    live=np.isfinite(base)
    x[live,:2]=np.column_stack([z[live].real,z[live].imag])
    return x


def objective(z,base,w):
    # Supervise only measured markers with the correct previously estimated floor.
    j=w['mark'][w['same']]
    delta=z[j]-w['truth'][w['same']]
    protect=abs(base[j]-w['truth'][w['same']])<=5.
    r=np.sqrt(.01+abs(delta)**2)
    soft5=expit((r-5.)/.55)
    soft3=expit((r-3.)/.60)
    weight=1.25+.65*protect
    smooth=np.sqrt(1.+(r/3.)**2)
    loss=weight*soft5+.25*soft3+.09*(smooth-1.)
    slope=weight*soft5*(1.-soft5)/.55+.25*soft3*(1.-soft3)/.60+.01*r/smooth
    g=np.zeros(len(z),complex)
    g[j]=delta*slope/r
    change=z-base
    step=np.where(w['reset'][1:],0j,np.diff(change))
    penalty=.002
    g[1:]+=2.*penalty*step
    g[:-1]-=2.*penalty*step
    value=float(loss.sum()+penalty*np.sum(abs(step)**2))
    return value,g


def gradient(net,w):
    shift,(h,prob)=forward(net,w)
    base=unpack(w)
    z,hist=screen.scan(base,w['reset'],shift,tape=True)
    loss,g=objective(z,base,w)
    d=screen.backward(hist,g)
    i=w['row']
    v=w['vec']-shift[i]
    dlogit=prob*(d[i].real*v.real+d[i].imag*v.imag)
    dh=(dlogit[:,None]*net['head'])*(1.-h*h)
    grads=dict(w=w['x'].T@dh,b=dh.sum(0),head=h.T@dlogit,intercept=np.array([dlogit.sum()]))
    return loss,grads
