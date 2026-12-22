"""Relative comparisons. Neither station identifiers nor marker coordinates enter the regressor."""
import numpy as np
from . import history as h


def radio(a,b):
    both=(a>0)&(b>0)
    n=both.sum(-1)
    na=(a>0).sum(-1)
    nb=(b>0).sum(-1)
    common=n.clip(1)
    gap=np.where(both,a-b,0.)
    mean=gap.sum(-1)/common
    centered=np.where(both,gap-mean[...,None].astype('f4'),0.)
    yield n
    yield n/(na+nb-n).clip(1)
    yield n/na.clip(1)
    yield n/nb.clip(1)
    yield np.abs(gap).sum(-1)/common
    yield abs(mean)
    yield np.abs(centered).sum(-1)/common
    yield (a*both).sum(-1)/np.maximum(1.,a.sum(-1))
    yield (b*both).sum(-1)/np.maximum(1.,b.sum(-1))
    yield np.max(np.where(both,np.minimum(a,b),0.),axis=-1)
    yield np.max(np.where(both,0.,a),axis=-1)
    yield np.max(np.where(both,0.,b),axis=-1)


def signal(x,b,ix,tag):
    a=x[tag][:,None]
    d=b[tag][ix]
    for value in radio(a,d):
        yield from value.transpose(2,0,1)
    a=x[tag+'_unit'][:,None]
    d=b[tag+'_unit'][ix]
    straight=(a*d).sum(-1)
    yield from straight.transpose(2,0,1)
    for delay in (1,2):
        first=(a[:,:,0]*d[:,:,delay]).sum(-1)
        last=(a[:,:,delay]*d[:,:,0]).sum(-1)
        shift=((a[:,:,0]-a[:,:,delay])*(d[:,:,0]-d[:,:,delay])).sum(-1)
        yield first
        yield last
        yield shift
        yield straight[:,:,0]-np.maximum(first,last)


def motion(x,b,ix):
    for key in ('ab','variation','direction'):
        yield (x[key][:,None]*b[key][ix]).sum(-1)
    both=x['seen'][:,None]&b['seen'][ix]
    valid=x['use'][:,None]&b['use'][ix]
    delta=x['mag'][:,None]-b['mag'][ix]
    a=x['disp'][:,None]
    d=b['disp'][ix]
    for width in (4,8,13):
        use=both[:,:,:width]
        n=use.sum(-1)
        yield n
        z=delta[:,:,:width,:]
        off=(z*use[...,None]).sum(2)/n.clip(1)[...,None]
        error=abs(z-off[:,:,None])
        for values in (abs(z),error):
            yield from ((values*use[...,None]).sum(2)/n.clip(1)[...,None]).transpose(2,0,1)
        ok=valid[:,:,:width]
        short=a[:,:,:width]-d[:,:,:width]
        yield ok.sum(2)
        yield (abs(short)*ok).sum(2)/ok.sum(2).clip(1)
        yield (abs(abs(a[:,:,:width])-abs(d[:,:,:width]))*ok).sum(2)/ok.sum(2).clip(1)


def features(x,b,ix,score,ok,enabled=True):
    z=b['z'][ix]
    gap=abs(z[:,None]-z[:,:,None])
    cols=[score,score-score[:,:1],np.broadcast_to(np.arange(h.TOP),score.shape)]
    for k in (3.,7.):
        close=(gap<=k)&ok[:,None]
        cols.extend([close.sum(2),np.sum(close*np.exp(score[:,None]-score[:,None,:1]),2)])
    cols.extend(motion(x,b,ix))
    if enabled:
        for key in ('wifi','ble'):
            cols.extend(signal(x,b,ix,key))
    a=np.stack(cols,axis=-1).astype('f4')
    if not np.isfinite(a).all():
        raise ValueError('Non-finite comparison')
    return np.round(a,4)


def batches(x,b,enabled=True):
    if not enabled:
        x=dict(x)
        for k in ('wifi_unit','ble_unit'):
            x[k]=np.zeros_like(x[k])
    ix,score,ok=h.shortlist(x,b)
    evidence=(x['seen'].sum(1)>=4)
    if enabled:
        evidence|=np.any(x['wifi_unit'][:,:2],axis=(1,2))|np.any(x['ble_unit'][:,:2],axis=(1,2))
    ok&=evidence[:,None]
    for j in range(0,len(ix),128):
        a=slice(j,j+128)
        yield a,b['z'][ix[a]],ok[a],features(h.pick(x,a),b,ix[a],score[a],ok[a],enabled)
