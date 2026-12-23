"""Small reflection-equivariant real-valued residual model, no serialized Python state."""
import numpy as np
from scipy.special import expit

WIDTHS=(40,20,2)
EPOCHS=32
SEED=71457


def forward(p,x):
    a=np.clip((x-p['mean'])/p['scale'],-6.,6.)
    b=np.tanh(a@p['w0']+p['b0'])
    c=np.tanh(b@p['w1']+p['b1'])
    return a,b,c,c@p['w2']+p['b2']


def radial(d):
    # Smooth robust loss plus soft 3 and 5 metre misses.
    r=np.sqrt(.01+(d*d).sum(1))
    huber=np.sqrt(1.+(r/2.5)**2)
    loss=2.5*(huber-1.)
    slope=r/(2.5*huber)
    for radius,w in ((3.,.9),(5.,1.8)):
        miss=expit((r-radius)/.65)
        loss+=w*miss
        slope+=(w/.65)*miss*(1.-miss)
    return loss,d*(slope/r)[:,None]


def grad(p,x,y):
    a,b,c,out=forward(p,x)
    loss,d=radial(out-y)
    g={}
    d/=len(x)
    for k,h in reversed(list(enumerate((a,b,c)))):
        g['w'+str(k)]=h.T@d
        g['b'+str(k)]=d.sum(0)
        if k:
            d=(d@p['w'+str(k)].T)*(1.-h*h)
    return float(loss.mean()),g


def init(x):
    rng=np.random.default_rng(SEED)
    p=dict(mean=x.mean(0),scale=x.std(0).clip(.05))
    n=x.shape[1]
    for i,k in enumerate(WIDTHS):
        p['w'+str(i)]=rng.normal(0.,(1. if i<2 else .18)/np.sqrt(n),(n,k))
        p['b'+str(i)]=np.zeros(k)
        n=k
    return p


def learn(x,y,parity,epochs=EPOCHS):
    if not len(x) or x.shape[1]!=len(parity) or y.shape!=(len(x),2) or not all(
            np.isfinite(a).all() for a in (x,y)):
        raise ValueError('Missing targets')
    x=np.vstack((x,x*parity))
    y=np.vstack((y,y*[1.,-1.]))
    p=init(x)
    m,v={},{}
    rng=np.random.default_rng(SEED+1)
    tick=0
    losses=[]
    for epoch in range(epochs):
        idx=rng.permutation(len(x))
        rate=.002*(.5+.5*np.cos(np.pi*epoch/epochs))+.00012
        for j in range(0,len(idx),192):
            selected=idx[j:j+192]
            _,g=grad(p,x[selected],y[selected])
            tick+=1
            for name,d in g.items():
                m[name]=.9*m.get(name,0.)+.1*d
                v[name]=.999*v.get(name,0.)+.001*d**2
                step=(m[name]/(1.-.9**tick))/(np.sqrt(v[name]/(1.-.999**tick))+1.e-8)
                p[name]-=rate*(step+.002*p[name])
        losses.append(round(float(np.mean(radial(forward(p,x)[-1]-y)[0])),6))
    return {k:a.round(10) for k,a in p.items()},losses


def decode(doc):
    p={k:np.asarray(a,dtype=float) for k,a in doc['params'].items()}
    n=len(p['mean'])
    expected={'mean':(n,),'scale':(n,)}
    for i,k in enumerate(WIDTHS):
        expected['w'+str(i)]=(n,k)
        expected['b'+str(i)]=(k,)
        n=k
    if (doc['format']!=1 or not len(p['mean']) or set(p)!=set(expected) or
            not all(a.shape==expected[k] and np.isfinite(a).all() for k,a in p.items())
            or np.any(p['scale']<=0)):
        raise ValueError('Invalid weights')
    return p


def offset(p,frame):
    x,parity,heading,valid,_=frame
    result=np.zeros(len(x),complex)
    if valid.any():
        a=forward(p,x[valid])[-1]
        b=forward(p,x[valid]*parity)[-1]
        jump=.5*(a[:,0]+b[:,0]+1j*(a[:,1]-b[:,1]))
        result[valid]=jump*heading[valid]
    return result
