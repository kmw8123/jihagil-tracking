"""A learned probability-like proximity score for fresh wireless scans.

Position is an offline target only. A score never observes checkpoint timing,
coordinates or the hardware ID of a query. No query changes the survey slots.
"""
from dataclasses import dataclass
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from tracking.train import xy
from . import signals
from .survey import split


def matrix(scan, keys):
    ids = np.searchsorted(keys, scan['token']).clip(0, len(keys)-1)
    use = keys[ids] == scan['token']
    ticks, row = np.unique(scan['tick'][use], return_inverse=True)
    x = np.zeros((len(ticks),len(keys)), dtype='f4')
    power = np.clip(100.+scan['rss'][use], 0., 65.)
    value = power*np.exp(-scan['age'][use]/18.)
    np.maximum.at(x, (row,ids[use]), value)
    age = np.bincount(row, weights=value*scan['age'][use], minlength=len(ticks))
    delay = age/np.maximum(.01,np.bincount(row, weights=value, minlength=len(ticks)))
    good = (x>0).sum(1)>=3
    return ticks[good], x[good], delay[good]


def positions(record, keys, origin):
    tick, x, age = matrix(record, keys)
    y = record['mark']
    points = xy(y, origin)
    z = points[:, 0]+1j*points[:, 1]
    t = record['t'][tick]-age
    j = np.searchsorted(y[:, 0],t).clip(1, len(y)-1)
    a = j-1
    dt = y[j,0]-y[a,0]
    frac = ((t-y[a,0])/dt).clip(0.,1.)
    same = y[j,3] == y[a,3]
    near = np.where(frac < .5, a, j)
    distance = abs(y[near,0]-t)
    use = (same & (dt<=45.) & (t<=y[-1,0]) & (t>=y[0,0])) | (distance<=2.)
    coords = np.where(same, z[a]+frac*(z[j]-z[a]), z[near])
    return x[use], coords[use], y[near,3][use]


def unit(a):
    return a/np.maximum(.001,np.linalg.norm(a,axis=1,keepdims=True))


def similarity(q, ref):
    # Every scan is compared independently to a fixed reference matrix.
    soft = unit(q**1.5)@unit(ref**1.5).T
    strong = unit(q**3)@unit(ref**3).T
    return np.round(.72*soft+.28*strong, 5)


def pairs(q, ref, sim):
    n = len(q)
    count = min(32,len(ref))
    idx = np.argsort(-sim,axis=1,kind='stable')[:,:count]
    a, b = q[:,None,:], ref[idx]
    mask = (a>0)&(b>0)
    overlap = mask.sum(2)
    active = np.maximum(1,overlap)
    aq, ar = (a>0).sum(2), (b>0).sum(2)
    d = a-b
    shift = (d*mask).sum(2)/active
    rms = np.sqrt(((d*mask)**2).sum(2)/active)
    abs_err = (np.abs(d)*mask).sum(2)/active
    cosine = np.take_along_axis(sim, idx, axis=1)
    values = [cosine, cosine-cosine[:,:1], overlap, overlap/np.maximum(1,aq+ar-overlap),
              overlap/aq, overlap/ar, shift, abs_err, rms,
              (a.max(2)-b.max(2)), ((a>28)&(b>28)).sum(2),
              (np.minimum(a,b)**2).sum(2)/np.maximum(1.,(np.maximum(a,b)**2).sum(2)),
              np.linalg.norm(d,axis=2)/np.sqrt(aq+ar-overlap)]
    for src,dst in ((a,b),(b,np.broadcast_to(a,b.shape))):
        best = np.argsort(-src,axis=2,kind='stable')[:,:,:3]
        found = np.take_along_axis(dst, best, axis=2)
        high = np.take_along_axis(src, best, axis=2)
        values.extend([found[:,:,0],abs(high[:,:,0]-found[:,:,0]),
                       (found>0).sum(2), abs(high-found).mean(2)])
    x = np.round(np.stack(values,axis=-1),4).astype('f4')
    return idx, x.reshape(n*count,-1)


def blocks(x, ref):
    for first in range(0,len(x),48):
        q = x[first:first+48]
        sim = similarity(q,ref)
        idx, features = pairs(q,ref,sim)
        yield slice(first, first+len(q)), idx, features, np.take_along_axis(sim,idx,axis=1)


@dataclass(repr=False)
class Model:
    keys: np.ndarray
    net: object
    x: np.ndarray
    z: np.ndarray
    floor: np.ndarray
    count: int


def fit(origin, omit=None):
    readings = [signals.load(pair) for pair in split(omit)[0]]
    keys = np.unique(np.concatenate([r['token'] for r in readings]))
    surveys = [positions(record, keys, origin) for record in readings]
    parts = []
    # Each labelled training scan queries the OTHER survey logs. Both
    # phones of a held-out path are entirely absent from the fit.
    for i,(x,z,f) in enumerate(surveys):
        others = [s for k,s in enumerate(surveys) if k!=i]
        xr,zr,fr = [np.concatenate(u) for u in zip(*others,strict=True)]
        for sl,idx,features,_ in blocks(x,xr):
            d = abs(z[sl,None]-zr[idx])
            y = ((f[sl,None]==fr[idx])*(.6*np.exp(-.5*(d/8.)**2)+.4*(d<=5.)))
            parts.append((features,y.ravel()))
    a,b = [np.concatenate(u) for u in zip(*parts,strict=True)]
    net = HistGradientBoostingRegressor(random_state=201603,learning_rate=.07,max_iter=85,
        max_leaf_nodes=12,min_samples_leaf=55,l2_regularization=6.,early_stopping=False).fit(a,b)
    atlas = [np.concatenate(u) for u in zip(*surveys,strict=True)]
    return Model(keys,net,*atlas,len(b))


def observe(model, scan):
    tick, x, delay = matrix(scan,model.keys)
    output = {}
    for sl,idx,features,sim in blocks(x,model.x):
        pred = model.net.predict(features).reshape(idx.shape).clip(0.,1.)
        for k,t in enumerate(tick[sl]):
            j = idx[k]
            output[int(t)] = (model.z[j], model.floor[j], pred[k], sim[k], delay[sl][k])
    return output
