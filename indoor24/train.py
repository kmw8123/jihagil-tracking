"""Real inertial speed-network training from sparse measured displacement labels."""
import hashlib,json
import numpy as np
from scipy.special import expit
from .ingest import HERE,CACHE
from tracking.source import dump,sha

def files(part):
    return sorted((CACHE/'features'/part).glob('*.npz'))

def load(part):
    XX=[];dd=[];ph=[];sz=[]
    for f in files(part):
        with np.load(f) as raw:
            r=dict(raw)
        if not len(r['t']):continue
        event=r['y']
        angle=np.cumsum(r['turn'])-.5*r['turn']
        ticks=np.searchsorted(r['t'],event[:,0],side='right')
        for diff,l,h in zip(np.diff(event,axis=0),ticks,ticks[1:]):
            dt=diff[0];d=np.linalg.norm(diff[1:])
            if dt<1.5 or dt>90 or h-l<1.7*dt or d>3.8*dt or r['valid'][l:h].mean()<.85:continue
            XX.append(r['X'][l:h,:86]);dd.append(d);sz.append(h-l)
            ph.append(.5*np.exp(1j*angle[l:h]))
    return np.vstack(XX),np.array(dd),np.array(sz),np.concatenate(ph)

def apply(x,p):
    h=np.tanh(x@p['W']+p['b'])
    return h,expit(h@p['v']+p['c'])

def speed(x,p):
    return apply(np.clip((x[:,:86]-p['mu'])/p['sd'],-5,5),p)[1]*3.5

def loss(p,x,d,n,phase,grad=False):
    start=np.r_[0,np.cumsum(n[:-1])]
    h,s=apply(x,p)
    displacement=np.add.reduceat(s*3.5*phase,start)
    E=(abs(displacement)-d)/(.5*n)
    if not grad:return float(np.abs(E).mean())
    direction=displacement/(1.e-7+abs(displacement))
    u=(direction*E/np.sqrt(1+(E/.2)**2))/(len(E)*(.5*n))
    ds=(np.repeat(u,n)*phase.conj()).real*s*(1-s)*3.5
    dh=(ds[:,None]*p['v'])*(1-h*h)
    return dict(W=x.T@dh,b=dh.sum(0),v=h.T@ds,c=ds.sum())

def main():
    assert len(files('train'))==7255 and len(files('validation'))==1164
    a=load('train'); b=load('validation')
    mu=a[0].mean(0,dtype=np.float64).astype('f')
    sd=a[0].std(0,dtype=np.float64).clip(.03).astype('f')
    for x,*rest in [a,b]:x[:]=np.clip((x-mu)/sd,-5,5)
    print('intervals',len(a[1]),len(b[1]),flush=True)
    rng=np.random.default_rng(735)
    x,d,n,phase=a
    p=dict(W=rng.normal(0,.032,(86,20)).astype('f'),b=np.zeros(20,'f'),
           v=rng.normal(0,.01,20).astype('f'),c=np.array(-.65,'f'))
    best=1e9;hist=[];step=0
    m={k:np.zeros_like(q) for k,q in p.items()};v={k:np.zeros_like(q) for k,q in p.items()}
    ends=np.r_[0,np.cumsum(n)]
    # Blocks only span full measured intervals. Shuffle without using future endpoints as features.
    batches=[(l,min(len(n),l+256)) for l in range(0,len(n),256)]
    for epoch in range(1,21):
        rng.shuffle(batches)
        for l,r in batches:
            step+=1;sl=slice(ends[l],ends[r])
            g=loss(p,x[sl],d[l:r],n[l:r],phase[sl],True)
            for k in p:
                q=g[k].astype('f')+.00005*p[k]
                m[k]=.9*m[k]+.1*q
                v[k]=.999*v[k]+.001*q*q
                p[k]-=.003*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-8)
        score=loss(p,*b)
        hist.append(dict(epoch=epoch,validation_mps=score))
        if score<best:
            best=score;winner=dict(epoch=epoch,validation_mps=score)
            state={k:q.copy() for k,q in p.items()}
        if epoch%5==0:print(epoch,score,flush=True)
    winner['train_mps']=loss(state,*a)
    np.savez(HERE/'speed.npz',**state,mu=mu,sd=sd)
    dump(HERE/'fit.json',dict(train_intervals=len(d),validation_intervals=len(b[1]),
         history=hist,selected=winner,sha=sha(HERE/'speed.npz')))
    print(winner)

if __name__=="__main__":main()
