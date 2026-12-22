"""Translate recent steps to local alternatives and compare only observed signals."""
import numpy as np
from scipy.spatial import cKDTree
from route_vote.audit import state,history

LAGS=np.array([0,2,4,8,12,18,24])
RING=np.exp(1j*np.pi*np.arange(8)/4.)
DELTAS=np.r_[0j,1.75*RING,3.75*RING,6.5*RING]


def grid(z,level):
    return np.c_[z.real.ravel(),z.imag.ravel(),50.*level.ravel()]


class Atlas:
    def __init__(self,data):
        pts=data['pts']
        if (pts.ndim!=2 or pts.shape[1]!=3 or len(pts)<4 or
               not np.isfinite(pts).all() or len(data['wifi'])!=len(pts)):
            raise ValueError('Missing training grid')
        self.data=data
        self.tree=cKDTree(pts*np.array([1.,1.,50.]))

    def project(self,z,floor):
        if not np.isfinite(z).all() or not np.isfinite(floor).all():raise ValueError('Invalid query')
        d,j=self.tree.query(grid(z,np.broadcast_to(floor,z.shape)),k=4)
        shape=(*z.shape,4)
        j=j.reshape(shape)
        d=d.reshape(shape).clip(0.,18.)
        return j,d


def query(d,obs,atlas):
    n=len(d['prior'])
    if len(obs['wifi'])!=n or len(obs['field'])!=n:raise ValueError('Bad sensor clock')
    s=state(dict(prior=d['prior'],v=d['delta']),d['pts'],d['p'],4)
    s['obs']=obs
    s['cos']=obs['wifi']@atlas.data['wifi'].T
    s['highest']=s['cos'].max(1)
    return s


def features(s,atlas,i,seed):
    if seed.shape!=i.shape or not len(i) or (i<0).any() or (i>=len(s['ok'])).any():
        raise ValueError('Invalid group of candidates')
    loc,w,travel,length,_=history(s,i,LAGS)
    good=np.isfinite(seed)&s['ok'][i]
    j=i[:,None]-LAGS
    use=(j>=s['start'][i,None])&good[:,None]
    j=np.maximum(j,s['start'][i,None])
    n=len(i)
    # Use direction over two seconds, with a longer fallback for quiet motion.
    v=np.where(use[:,2]&(abs(travel[:,2])>.2),travel[:,2],
           np.where(use[:,4],travel[:,4],0j))
    direction=np.where(abs(v)>.2,v/np.maximum(abs(v),1.e-8),1.+0j)
    delta=direction[:,None]*DELTAS[None]
    z=np.where(good,seed,0j)[:,None]+delta
    origin=z[:,:,None]-np.where(use,travel,0j)[:,None]
    level=np.where(good,s['level'][i],0.)
    k,distance=atlas.project(origin,level[:,None,None])
    a=atlas.data
    o=s['obs']
    kernel=np.exp(-.5*(distance/2.)**2)*(distance<8.)
    wi=kernel*np.minimum(1.,.20*a['nr'][k])
    mi=kernel*np.minimum(1.,.20*a['nm'][k])
    sample=s['cos'][j[:,None,:,None],k]
    strength=wi.sum(3)
    b=mi.sum(3)
    cos=(sample*wi).sum(3)/np.maximum(strength,1.e-6)
    ref=s['highest'][j][:,None,:]
    maxsim=np.max(np.where(wi>1.e-4,sample,0.),axis=3)
    comparable=o['radio'][j][:,None,:]&(strength>1.e-4)
    field=o['field'][j][:,None]
    known=o['mag'][j][:,None,:]&(b>1.e-4)
    # The vertical and horizontal components depend on the gravity estimate, not device axes.
    m=(a['mag'][k]*mi[...,None]).sum(3)/np.maximum(b[...,None],1.e-6)
    dev=(a['dev'][k]*mi[...,None]).sum(3)/np.maximum(b[...,None],1.e-6)
    residual=m-field
    err=np.minimum(6.,abs(residual)/(dev+4.))
    path_delta=abs(residual-residual[:,:,:1]).clip(0.,30.)
    euclidean=abs(z[:,:,None,None]-loc[:,None])
    density=(w[:,None]*np.exp(-.5*(euclidean/(2.6+.12*length[:,None,:,None]))**2)).sum(3)
    tight=(w[:,None]*np.exp(-.5*(euclidean/1.7)**2)).sum(3)
    one=np.ones_like(z.real)
    offset=one*DELTAS
    vec=[abs(offset),offset.real,abs(offset.imag),offset.imag,
          one*abs(v[:,None]),one*np.where(use,length,0.).max(1)[:,None],
          one*use.sum(1)[:,None],one*o['radio'][j][:,:1],one*o['mag'][j][:,:1]]
    for decay in (1.5,7.):
        g=use[:,None]*np.exp(-LAGS[None,None]/(2.*decay))
        def avg(value,ok=True):
            weight=g*ok
            return one*(value*weight).sum(2)/weight.sum(2).clip(1.e-8)
        base=[avg(distance[:,:,:,0].clip(0.,9.)),avg(strength),avg(b),
              avg(comparable),avg(known),avg(cos,comparable),avg(cos-ref,comparable),
              avg(maxsim,comparable),avg(err[:,:,:,0],known),avg(err.mean(3),known),
              avg(path_delta.mean(3),known&known[:,:,:1]),avg(dev.mean(3),known),
              avg(density),avg(tight),avg(density/(w.sum(2)[:,None]+.012))]
        vec.extend(base)
        for q in (base[0],base[5],base[7],base[8],base[9],base[10],base[-3],base[-2]):
            vec.extend([q-q[:,:1],q-q.mean(1,keepdims=True)])
    x=np.stack(vec,axis=-1)
    return z,np.where(good[:,None,None],x,0.).astype('f4')


def chunks(s,atlas,i,seed):
    for u in range(0,len(i),96):
        idx=i[u:u+96]
        yield idx,features(s,atlas,idx,seed[u:u+96])
