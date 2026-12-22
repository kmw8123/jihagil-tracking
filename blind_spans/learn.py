"""Leave-one-survey-out speed learning. No held survey labels or observations in fit."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit


def pack(d,ts,z,levels):
    """Train on chord lengths measured at consecutive named positions, no synthetic labels."""
    pairs=[]
    ix=d['t'].searchsorted(ts,side='right')
    for i,dt in enumerate(np.diff(ts)):
        a,b=ix[i:i+2]
        length=abs(z[i+1]-z[i])
        if not 3<=dt<=120 or levels[i]!=levels[i+1] or length>3.*dt or b<=a:continue
        if np.mean(d['valid'][a:b])<.92:continue
        pairs.append((d['x'][a:b],d['relative'][a:b],length,dt))
    return pairs


def train(by_site,omit):
    from tracking.train import forward
    if omit not in by_site:raise ValueError('Unknown survey')
    pairs=[p for yr,q in by_site.items() if yr!=omit for p in q]
    x,angle,d,t=zip(*pairs)
    x=np.vstack(x)
    a=csr_matrix((.5*np.concatenate(angle),np.arange(len(x)),np.r_[0,np.cumsum([len(b) for b in angle])]),
                 shape=(len(pairs),len(x)))
    mu=x.mean(0)
    scale=x.std(0).clip(.025)
    x=np.clip((x-mu)/scale,-5.,5.)
    train_data=x,a,np.asarray(d),np.asarray(t)
    # Fixed before evaluating any prediction from these models. No validation splitting.
    rng=np.random.default_rng(1222)
    p=dict(W=rng.normal(0.,.50/np.sqrt(len(mu)),(len(mu),16)),b=np.zeros(16),
           v=rng.normal(0.,.05,16),c=np.array(-.6))
    m={k:np.zeros_like(z) for k,z in p.items()}
    v={k:np.zeros_like(z) for k,z in p.items()}
    for n in range(1,41):
        _,grad=forward(p,train_data,True)
        for k in p:
            h=grad[k]+p[k]*.00006
            m[k]=.9*m[k]+.1*h
            v[k]=.999*v[k]+.001*h*h
            p[k]-=.008*(m[k]/(1-.9**n))/(np.sqrt(v[k]/(1-.999**n))+1.e-8)
    return dict(**p,mu=mu,sd=scale),dict(segments=len(d),ticks=len(x))


def apply(d,net):
    x=np.clip((d['x']-net['mu'])/net['sd'],-5.,5.)
    h=np.tanh(x@net['W']+net['b'])
    step=1.5*expit(h@net['v']+net['c'])*d['valid']
    return dict(d,external_step=step)
