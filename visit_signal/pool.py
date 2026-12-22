"""Aggregate past radio and motion similarity across independent survey recordings."""
import numpy as np
from signal_sequence import history as h,early


def encode(w,v,f,ticks,keys,mode):
    # Clear the packet stream before encoding when both channels are masked.
    if mode=='none':
        w=dict(w,selected=np.zeros(len(w['time']),bool))
    x=early.encode(w,v,f,ticks,keys,'sparse' if mode=='none' else mode)
    return x


def marker(w,keys):
    y=w['mark'][1:]
    idx=w['t'].searchsorted(y[:,0],side='right')-1
    if (idx<0).any() or np.any(y[:,0]-w['t'][idx]>.501):
        raise ValueError('Training time mismatch')
    x=encode(w,w['v'],w['f'],idx,keys,'full')
    return dict(x,z=w['z'][1:],floor=y[:,3])


def survey(rows,indices):
    refs=[rows[j] for j in indices]
    keys=h.channels(refs)
    bank=h.join([marker(w,keys) for w in refs])
    levels={}
    for f in np.unique(bank['floor']):
        i=np.flatnonzero(bank['floor']==f)
        i=i[np.argsort(bank['z'][i],kind='stable')]
        z,start,n=np.unique(bank['z'][i],return_index=True,return_counts=True)
        ix=np.repeat(np.arange(len(z)),n)
        levels[f]=(h.pick(bank,i),z,start,n,ix)
    return keys,levels


def product(x,y):
    # Consistent products regardless of replay chunk size.
    return np.round(x.astype(float)@y.astype(float).T,6).astype('f4')


def distances(x,b,enabled):
    sim={k:product(x[k],b[k]) for k in ('direction','ab','variation')}
    shape=.9*sim['direction']+1.2*sim['ab']+.95*sim['variation']
    radio=np.zeros_like(shape)
    if enabled:
        for k,weight in [('wifi',3.),('ble',1.25)]:
            a=x[k+'_unit']
            y=b[k+'_unit']
            for j,scale in enumerate((1.,.66,.38)):
                key=k+str(j)
                sim[key]=product(a[:,j],y[:,j])
                radio+=weight*scale*sim[key]
            mask=x[k][:,0]>0
            other=b[k][:,0]>0
            common=product(mask,other)
            sim[k+'overlap']=common/(mask.sum(1)[:,None]+other.sum(1)-common).clip(1)
            sim[k+'delay']=product(a[:,0],y[:,1])
            sim[k+'lead']=product(a[:,1],y[:,0])
            sim[k+'change']=product(a[:,0]-a[:,1],y[:,0]-y[:,1])
            sim[k+'shared']=product(a[:,0]**2,other)
            sim[k+'expected']=product(mask,y[:,0]**2)
        sim['radio']=radio
    # A noisy magnetic field at the endpoint can still have a useful horizontal or vertical component.
    m=x['mag'][:,0].astype(float)
    r=b['mag'][:,0].astype(float)
    d=abs(m[:,None]-r[None])
    ok=x['seen'][:,0,None]&b['seen'][None,:,0]
    for j in range(3):
        sim['field'+str(j)]=ok/(1.+(d[:,:,j]/6.)**2)
    sim['field']=ok/(1.+(d*d).sum(2)/64.)
    sim['shape']=shape
    sim['weight']=np.round(shape+radio,4)
    return sim


def columns(x,bank,enabled):
    b,z,start,n,ix=bank
    sims=distances(x,b,enabled)
    score=sims['weight']
    best=np.maximum.reduceat(score,start,axis=1)
    pos=np.minimum.reduceat(np.where(score==best[:,ix],np.arange(len(ix)),len(ix)),start,axis=1)
    keep=np.argsort(-best,axis=1,kind='stable')[:,:h.TOP]
    row=np.arange(len(keep))[:,None]
    chosen=pos[row,keep]
    loc=z[keep]
    strength=best[row,keep]
    ratings=[strength,strength-strength[:,:1],np.broadcast_to(np.arange(keep.shape[1]),keep.shape)]
    # No absolute survey identifier, coordinate or floor is a feature.
    d=abs(loc[:,:,None]-loc[:,None])
    for radius in (3.,7.):
        ratings.extend([(d<=radius).sum(2),np.sum((d<=radius)*np.exp(strength[:,None]-strength[:,:1,None]),2)])
    for a in sims.values():
        ratings.append(a[row,chosen])
    for k in ('seen','use'):
        ratings.extend([x[k].sum(1)[:,None],b[k][chosen].sum(2)])
    if enabled:
        for key in ('wifi','ble'):
            for j in (0,1):
                ratings.extend([(x[key][:,j]>0).sum(1)[:,None],(b[key][:,j]>0).sum(1)[chosen]])
    plain=len(ratings)
    ratings.append(np.log1p(n[keep]))
    for a in sims.values():
        peak=np.maximum.reduceat(a,start,axis=1)[row,keep]
        mean=np.add.reduceat(a,start,axis=1)[row,keep]/n[keep]
        second=np.add.reduceat(a*a,start,axis=1)[row,keep]/n[keep]
        dev=np.sqrt(np.maximum(0.,second-mean*mean))
        ratings.extend([peak,mean,dev,peak-peak.max(1,keepdims=True),mean-mean.max(1,keepdims=True)])
    for name in (['weight','radio','wifi0','ble0','shape','field'] if enabled else ['weight','shape','field']):
        a=sims[name]
        peak=np.maximum.reduceat(a,start,axis=1)
        temp=1. if name in ('weight','radio') else .2
        mass=np.add.reduceat(np.exp((a-peak[:,ix])/temp),start,axis=1)/n
        ev=peak+temp*np.log(mass.clip(1.e-7))
        ratings.extend([ev[row,keep],ev[row,keep]-ev.max(1,keepdims=True),mass[row,keep]])
    vals=np.stack(np.broadcast_arrays(*ratings),axis=2)
    if not np.isfinite(vals).all():
        raise ValueError('Invalid similarity')
    return loc,np.round(vals,4).astype('f4'),plain


def batches(x,levels,enabled):
    for f,mapdata in levels.items():
        ids=np.flatnonzero((x['floor']==f)&((x['seen'].sum(1)>=4)| (early.active(x) if enabled else False)))
        for j in range(0,len(ids),96):
            take=ids[j:j+96]
            yield take,*columns(h.pick(x,take),mapdata,enabled)
