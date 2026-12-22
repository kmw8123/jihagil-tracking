"""Check learned motion hypotheses against an existing trajectory distribution."""
import numpy as np
from .pool import K,MAG,early,history,evidence

AGES=np.array([0,2,4,6,8,12,16,20,24])
REVIEW=4


def peaks(z,w):
    """Summarize the 24 reference probabilities, one spatial mode at a time."""
    if (z.shape!=w.shape or not np.isfinite(z).all() or not np.isfinite(w).all()
            or (w<0.).any() or (w.sum(1)>1.001).any()):
        raise ValueError('Passage scores must be a finite subdistribution')
    rows=np.arange(len(z))
    affinity=np.exp(-.5*(abs(z[:,:,None]-z[:,None])/2.8)**2)
    weights=w.copy()
    points=[]
    mass=[]
    for _ in range(MAG):
        density=(affinity*weights[:,None]).sum(2)
        best=np.where(weights>0.,density,-1.).argmax(1)
        v=affinity[rows,best]*weights
        q=v.sum(1)
        x=(v*z).sum(1)/q.clip(1.e-8)
        points.append(x)
        mass.append(q)
        weights=np.where(abs(z-z[rows,best,None])<4.,0.,weights)
    return np.stack(points,1),np.stack(mass,1)


def context(d,dist,t):
    j=t[:,None]-AGES
    valid=(j>=d['start'][t,None])&d['ok'][t,None]
    j=j.clip(0)
    motion=d['move'][t,None]-d['move'][j]
    return (dist['z'][j]+motion[:,:,None],dist['w'][j]*valid[:,:,None],motion,valid)


def support(c,z,g):
    x,w,move,valid=c
    gap=abs(x[:,None]-z[:,:,None,None]+g[:,:,None,None]*move[:,None,:,None])
    heat=(np.exp(-.5*(gap/3.)**2)*w[:,None]).sum(3)
    a,b=heat[:,:,REVIEW:],heat[:,:,:REVIEW]
    # Missing time bins cannot endorse a track.
    trust=.40*a.mean(2)+.60*b.mean(2)
    confirmed=((a>.20).sum(2)>=2)&((b>.20).sum(2)>=1)
    return trust,confirmed


def generate(d,dist,t):
    h=history(d,t,False)
    h['w'][:,:,MAG:]=0.
    # Use only integer ages 4, 6, 8, 10 and 12 s for the older hypotheses.
    h['w'][:,1::2,:]=0.
    return early(h)


def evaluate(d,dist,compressed,t,anchors,p,models):
    z,g,ok=generate(compressed,dist,t)
    x,e,l=evidence(history(d,t),z,g)
    rated=(e>=1)&(l>=1)&ok
    score=np.zeros_like(z.real)
    if rated.any():
        score[rated]=.5*sum(models[k+'_long'].predict(x[rated]).clip(0.,1.) for k in ('route','session'))
    loc=np.c_[p['z'][t],z,anchors]
    gain=np.c_[p['g'][t],g,np.zeros_like(anchors)]
    trust,confirmed=support(context(d,dist,t),loc,gain)
    return dict(z=z,g=g,ok=ok,model=score,trust=trust,confirmed=confirmed)


def add(d,dist,views,p,models):
    z,w=peaks(dist['z'],dist['w'])
    compressed=dict(d,m=z,weight=w)
    rows=[]
    for start in range(0,len(z),96):
        t=np.arange(start,min(start+96,len(z)))
        anchors=np.where(d['ok'][t,None],views[t],0j)
        rows.append(evaluate(d,dist,compressed,t,anchors,p,models))
    return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}


def choose(p,u,j,mode):
    """Keep alternative proposals separate until both judges have voted."""
    if mode not in ('check','extend','passages'):
        raise ValueError('Unknown mode')
    hard=mode=='passages'
    take=slice(2*K,4*K) if hard else slice(0,2*K if mode=='check' else 4*K)
    z=np.c_[p['z'],u['z']][:,take]
    g=np.c_[p['g'],u['g']][:,take]
    trust=u['trust'][:,take]
    valid=np.c_[p['ok'],u['ok']][:,take]&u['confirmed'][:,take]
    learned=(p['route']+p['session'])*.5
    value=trust if hard else .5*(trust+np.c_[learned[:,:-1],u['model']][:,take])
    prior=u['trust'][:,4*K+j]
    if not hard:
        prior=.5*(prior+learned[:,-1])
    # The original decision rule expects 2*K alternatives, so preserve the
    # best 2*K by score. Empty slots cannot take priority over supported ones.
    top=np.argsort(-np.where(valid,value,-1.),axis=1,kind='stable')[:,:2*K]
    i=np.arange(len(z))[:,None]
    scores=np.c_[value[i,top],prior]
    return dict(z=z[i,top],g=g[i,top],ok=valid[i,top],
                route=scores,session=scores,usable=p['usable'])
