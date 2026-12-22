"""Direct 2D velocity head. Sparse interval vector loss with a robust tail."""
import json
import numpy as np
from .features import STORE,HERE
from tracking.source import dump, sha

def predict(x,net):
    z=np.clip((x-net['mu'])/net['sd'],-5,5)
    return apply(z,net)[1]
def apply(z,p):
    h=np.tanh(z@p['W']+p['b'])
    v=h@p['V']+p['c']
    return h,v[:,0]+1j*v[:,1]
def loss(p,x,ang,n,d,grad=False):
    starts=np.r_[0,np.cumsum(n[:-1])]
    h,v=apply(x,p)
    err=(np.add.reduceat(ang*v,starts)-2*d)/n
    if not grad:return float(np.mean(np.abs(err)))
    weight=err/(len(n)*n*np.sqrt(1+(np.abs(err)/.30)**2))
    dv=np.repeat(weight,n)*ang.conj()
    g=np.c_[dv.real,dv.imag].astype('f')
    dh=(g@p['V'].T)*(1-h*h)
    return dict(W=x.T@dh,b=dh.sum(0),V=h.T@g,c=g.sum(0))
def fit():
    a,b=(dict(np.load(STORE/(k+'_pack.npz'))) for k in ['train','validation'])
    mu=a['x'].mean(0,dtype=np.float64).astype('f')
    sd=a['x'].std(0,dtype=np.float64).clip(.03).astype('f')
    for data in [a,b]:
        data['x'][:]=np.clip((data['x']-mu)/sd,-5,5)
    rng=np.random.default_rng(903)
    p=dict(W=rng.normal(0,.025,(len(mu),32)).astype('f'),b=np.zeros(32,'f'),
           V=rng.normal(0,.012,(32,2)).astype('f'),c=np.array([1.,0.],'f'))
    n=a['n']
    limits=np.r_[0,np.cumsum(n)]
    batches=[(l,min(len(n),l+256)) for l in range(0,len(n),256)]
    m={k:np.zeros_like(v) for k,v in p.items()}
    s={k:v.copy() for k,v in m.items()}
    step=0;winner=np.inf;hist=[]
    for epoch in range(1,26):
        rng.shuffle(batches)
        for l,r in batches:
            step+=1
            ix=slice(limits[l],limits[r])
            g=loss(p,a['x'][ix],a['ang'][ix],n[l:r],a['d'][l:r],True)
            for k in p:
                q=g[k]+.00010*p[k]
                m[k]=.9*m[k]+.1*q
                s[k]=.999*s[k]+.001*q*q
                lr=.002 if epoch<=16 else .00065
                p[k]-=lr*(m[k]/(1-.9**step))/(np.sqrt(s[k]/(1-.999**step))+1.e-8)
        e=loss(p,**b)
        hist.append(dict(epoch=epoch,val_mps=e))
        if e<winner:
            winner=e
            selected=epoch
            state={k:v.copy() for k,v in p.items()}
        if epoch%5==0:print(epoch,e,flush=True)
    np.savez(HERE/'velocity.npz',**state,mu=mu,sd=sd)
    info=dict(history=hist,train_mps=loss(state,**a),validation_mps=winner,
              train_intervals=len(n),validation_intervals=len(b['n']),selected=selected,
              model=sha(HERE/'velocity.npz'))
    dump(HERE/'fit.json',info)
    print(selected,winner,flush=True)
if __name__=='__main__':fit()
