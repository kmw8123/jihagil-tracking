"""Weakly supervised meter-scale velocity. Input features are relative and causal."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit
from .source import TRAIN,files,label,view,smooth,check
from tracking.train import xy

def pack():
    xs=[];weights=[];dist=[];dt=[];ix=[];arcs=[];heights=[]
    base=0;totals={}
    for s,f in files(TRAIN):
        w=view(s,f)
        y=label(f)
        t=w['t']
        x=w['x']
        z=xy(y,y[0,1:3])
        prev=len(dist)
        for i,(a,b) in enumerate(zip(y,y[1:])):
            lo,hi=t.searchsorted([a[0],b[0]],side='right')
            T=b[0]-a[0]
            d=np.linalg.norm(z[i+1]-z[i])
            if b[3]!=a[3]:
                p=w['p'][[lo,hi]]
                if np.isfinite(p).all():
                    h=-8434.5*np.log(p[1]/p[0])/(b[3]-a[3])
                    if 2.<h<8.:heights.append(h)
                continue
            if T<3 or T>125 or d/T>3 or hi-lo<1.84*T:continue
            sl=slice(lo,hi)
            if not w['hasgyro'] or w['valid'][sl].mean()<.92: continue
            dt.append(T);dist.append(d)
            ix.append(np.arange(lo,hi)+base)
            arcs.append(.5*np.exp(1j*(w['phi'][sl]-.5*w['turn'][sl]))*w['valid'][sl])
        n=len(dist)-prev
        weights.extend([s]*n)
        totals[s]=totals.get(s,0)+n
        base+=len(x);xs.append(x)
    a=csr_matrix((np.concatenate(arcs),np.concatenate(ix),np.r_[0,np.cumsum(list(map(len,ix)))]),
                 shape=(len(ix),base))
    used=np.unique(a.indices)
    x=np.vstack(xs)[used].astype('f')
    a=a[:,used]
    ww=np.array([1./len(totals)/totals[s] for s in weights])
    check(all(totals.values()) and len(heights)>0,'Training support')
    info=dict(chords=totals,barometer_transitions=len(heights))
    return x,a,np.array(dist),np.array(dt),ww,float(np.median(heights)),info

def train(epochs=(12,30,60)):
    x,a,d,dt,ww,height,info=pack()
    mu=x.mean(0,dtype='d').astype('f')
    sd=np.maximum(.005,x.std(0,dtype='d').astype('f'))
    x=np.clip((x-mu)/sd,-5,5)
    rng=np.random.default_rng(812315)
    p=dict(W=rng.normal(0,.5/np.sqrt(len(mu)),(len(mu),16)).astype('f'),
           b=np.zeros(16,'f'),v=rng.normal(0,.12,16).astype('f'),c=np.array(-.45,'f'))
    m={k:np.zeros_like(v) for k,v in p.items()};v={k:np.zeros_like(x) for k,x in p.items()}
    adj=a.conjugate().T
    for epoch in range(1,max(epochs)+1):
        h=np.tanh(x@p['W']+p['b'])
        prob=expit(h@p['v']+p['c'])
        z=a@(3*prob)
        err=(np.abs(z)-d)/dt
        grad=ww*err/np.sqrt(1+(err/.17)**2)/dt
        ds=(adj@(grad*z/(np.abs(z)+1e-8))).real.astype('f')*3*prob*(1-prob)
        dh=np.outer(ds,p['v'])*(1-h*h)
        g=dict(v=h.T@ds,c=ds.sum(),W=x.T@dh,b=dh.sum(0))
        for k in p:
            u=g[k]+p[k]*.00006
            m[k]=.9*m[k]+.1*u
            v[k]=.999*v[k]+.001*u*u
            p[k]-=.008*(m[k]/(1-.9**epoch))/(np.sqrt(v[k]/(1-.999**epoch))+1e-8)
        if epoch in epochs:
            yield dict(**{k:y.copy() for k,y in p.items()},mu=mu,sd=sd,height=np.array(height)), info

def floors(p,start,height):
    # Honor a missing barometer by retaining the starting floor as an explicit baseline.
    valid=np.isfinite(p)
    ref=None;count=0;direction=0;level=0;out=[]
    for good,pt in zip(valid,p):
        if good:
            if ref is None:ref=pt
            h=-8434.5*np.log(pt/ref)
            sign=int(np.sign(h)) if abs(h)>.65*height else 0
            count=count+1 if sign and sign==direction else int(sign!=0)
            direction=sign
            if count>=2:
                level+=direction
                ref*=np.exp(-direction*height/8434.5)
                count=0
            elif abs(h)<.25*height:ref+=.015*(pt-ref)
        else:count=0
        out.append(start+level)
    return np.array(out[1:])

def predict(w,net,alpha):
    speed=1.3*(w['energy']>.12)
    if net is not None:
        x=np.clip((w['x']-net['mu'])/net['sd'],-5,5)
        speed=3*expit(np.tanh(x@net['W']+net['b'])@net['v']+net['c'])
    phi=w['phi']-.5*w['turn']
    filt=smooth(w['phase'],alpha if w['hasgyro'] else .62)
    ok=w['valid']&(np.abs(filt)>.01)
    delta=np.where(ok,.5*speed*np.exp(1j*(phi+np.angle(filt))),0j)
    f=floors(w['p'],w['start'][3],4. if net is None else float(net['height']))
    z=np.cumsum(delta)
    tracks=np.c_[z.real,z.imag,f]
    tracks[~ok]=np.nan
    return tracks
