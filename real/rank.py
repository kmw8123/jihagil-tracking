"""Candidate ranking training and forward pass. The axis_rank configuration only."""
import numpy as np
from scipy.special import softmax,expit,log_softmax
CFG=dict(width=56,seed=6092,epochs=20,drop=.12,sub=23,rank=.34,pair=.35)

HEADS=['hit5','hit3','gain075','loss075','gain5','loss5','distance_gain','regret','percentile']
def label(z,y):
    # True points are used only at surveyed instants.
    dist=np.abs(z-y[:,None])
    b=dist[:,:1];delta=b-dist
    from scipy.stats import rankdata
    perc=(z.shape[1]-rankdata(dist,method='average',axis=1))/max(1.,z.shape[1]-1)
    return np.stack([dist<=5.,dist<=3.,delta>=.75,delta<=-.75,
        (dist<=5.)&(b>5.),(dist>5.)&(b<=5.),np.clip(delta/8,-1.,1.),
        np.exp(-(dist-dist.min(1,keepdims=True))/4.),perc],axis=-1).astype('f')
def fit_normalize(x,labels,config):
    use=np.arange(len(labels),dtype='i')
    q=x.reshape(-1,x.shape[-1])[::9, :]
    a=np.arcsinh(q[:,use])
    mu=np.mean(a,axis=0,dtype='d').astype('f')
    sig=np.maximum(.16,np.std(a,axis=0,dtype='d')).astype('f')
    return dict(use=use,mu=mu,sig=sig)
def transform(x,context):
    # Fixed training-only robust whitening. No centering by the test walk.
    xx=np.ascontiguousarray(x.reshape(-1,x.shape[-1])[:,context['use']])
    np.arcsinh(xx,out=xx)
    np.subtract(xx,context['mu'],out=xx)
    np.divide(xx,context['sig'],out=xx)
    np.clip(xx,-4.,4.,out=xx)
    return xx.reshape(*x.shape[:-1],-1)
def init(d,w,rng):
    def st(a,b,s):return rng.normal(0.,s/(a**.5),(a,b)).astype('f')
    return dict(w0=st(d,w,1.4),b0=np.zeros(w,'f'),
        w1=st(w,w//2,1.36),b1=np.zeros(w//2,'f'),
        w2=st(w//2,9,.59),b2=np.array([-1.,-1.6,-.6,-.6,-2.,-2.,0.,-.7,0.],'f'))
def silu(a):
    s=expit(a)
    return a*s,s*(1.+a*(1.-s))
def output(logits):
    p=expit(logits);p[...,6]=np.tanh(logits[...,6])
    return p
def network(x,b):
    h=(x@b['w0'])+b['b0'];h*=expit(h)
    h=(h@b['w1'])+b['b1'];h*=expit(h)
    return output(h@b['w2']+b['b2'])
def infer(x,bundle):
    xx=x.reshape(-1,x.shape[-1]);out=np.empty((len(xx),9),'f')
    for i in range(0,len(xx),12288):
        out[i:i+12288]=network(transform(xx[i:i+12288],bundle),bundle)
    return out.reshape(*x.shape[:-1],9)

HEAD_W=np.array([1.75,.72,.60,.70,.64,.84,.58,.38,.28],'f')
MERIT=np.array([1.1,.24,.28,-.31,.42,-.50,.40,.60,.54],'f')
def loss(logits,y,cfg):
    # Marginal probability targets and smooth distance gain.
    b,m,_=y.shape
    p=output(logits)
    l=np.maximum(logits,0.)-logits*y+np.log1p(np.exp(-np.abs(logits)))
    e=(p-y)
    l[...,6]=.5*e[...,6]**2
    dp=p*(1.-p);dp[...,6]=1.-p[...,6]**2
    grad=e.copy();grad[...,6]*=dp[...,6]
    val=(l*HEAD_W).mean(axis=(0,1)).sum()
    grad*=HEAD_W/(b*m)
    # Compare all proposals in the same tick. Penalize selecting failed candidates over rescued ones.
    if cfg['rank'] or cfg['pair']:
        u=(p*MERIT).sum(-1)
        truth=(y*MERIT).sum(-1)
        w=softmax(1.22*truth,axis=1)
        rate=2.2
        delta=cfg['rank']*(softmax(rate*u,axis=1)-w)*rate/b
        val-=cfg['rank']*(w*log_softmax(rate*u,axis=1)).sum()/b
        # Pair each candidate against the original position. Equal target merit gives a 50/50 preference.
        target=expit((truth-truth[:,:1])*1.43)
        a=(u-u[:,:1])*rate
        pair=cfg['pair']*(expit(a)-target)*rate/(b*m)
        pair[:,0]-=pair.sum(1)
        val+=cfg['pair']*np.mean(np.maximum(a,0.)-target*a+np.log1p(np.exp(-abs(a))))
        grad+=(delta+pair)[...,None]*dp*MERIT
    return float(val),grad
def backward(x,y,w,cfg,rng):
    m=x.shape[1]
    x=x.reshape(-1,x.shape[-1])
    # Independent feature/channel dropout per marker, shared by all alternatives at that marker.
    def mask(a,t):
        if t:
            r=(rng.random((len(y),1,a.shape[-1]))>=t).astype(a.dtype)/(1.-t)
            a=(a.reshape(len(y),m,-1)*r).reshape(a.shape)
            return a,r
        return a,1.
    a0,d0=silu(x@w['w0']+w['b0'])
    h0,drop=mask(a0,cfg['drop'])
    h1,d1=silu(h0@w['w1']+w['b1'])
    out=h1@w['w2']+w['b2']
    value,grad=loss(out.reshape(y.shape),y,cfg)
    g=grad.reshape(-1,9)
    g1=(g@w['w2'].T)*d1
    g0=((g1@w['w1'].T).reshape(len(y),m,-1)*drop).reshape(a0.shape)*d0
    return value,dict(w0=x.T@g0,b0=g0.sum(0),w1=h0.T@g1,b1=g1.sum(0),w2=h1.T@g,b2=g.sum(0))

def train(x,z,y,g,labels,cfg):
    pre=fit_normalize(x,labels,cfg)
    f=transform(x,pre);t=label(z,y)
    rand=np.random.default_rng(cfg['seed'])
    n,m,d=f.shape;b=48
    params=init(d,cfg['width'],rand)
    mean={k:np.zeros_like(a) for k,a in params.items()};var={k:np.zeros_like(a) for k,a in params.items()}
    ema={k:a.copy() for k,a in params.items()}
    ts=0;trace=[]
    group_weights={s:np.sum(g==s)**(-.73) for s in set(g)};p=np.array([group_weights[s] for s in g])
    p/=p.sum()
    for e in range(cfg['epochs']):
        idx=rand.choice(len(y),size=n,replace=True,p=p)
        losses=[];step=.00032+.0021*(1.+np.cos(np.pi*e/cfg['epochs']))*.5
        for start in range(0,n,b):
            k=idx[start:start+b,None]
            j=np.argsort(rand.random((len(k),m-1)),axis=1)[:,:cfg['sub']-1]+1
            j=np.c_[np.zeros(len(k),dtype='i'),j]
            val,grads=backward(f[k,j],t[k,j],params,cfg,rand)
            ts+=1;lr=step*np.sqrt(1.-.999**ts)/(1.-.9**ts)
            for key,a in params.items():
                u=grads[key]
                mean[key]*=.9;mean[key]+=.1*u
                var[key]*=.999;var[key]+=.001*u*u
                a*=1.-step*.001
                a-=lr*mean[key]/(np.sqrt(var[key])+1.e-8)
                ema[key]*=.968;ema[key]+=.032*a
            losses.append(val)
        trace.append(round(float(np.mean(losses)),6))
    assert np.isfinite(trace).all()
    return {**ema,**pre},trace
