"""Align independent site votes to the current time using the measured step history."""
import numpy as np
from .tree import infer
from .train import file,MODES,catalogue


def load(year):
    data = {}
    markers = catalogue(year)
    for k in MODES:
        with np.load(file(year,k),allow_pickle=False) as z:
            data[k] = dict(z),markers[z['classes']]
    return data


def likelihood(model,features):
    w,points = model
    x,ok = features
    p = infer(w,x[:,w['keep']])
    p[~ok] = 0.
    return points,p


def votes(path,steps,points,prob):
    """Return local alternatives and confidence. Keep the current level unchanged."""
    if prob.shape!=(len(steps),len(points)) or len(path)!=len(steps):raise ValueError('Alignment shape')
    if not len(points):raise ValueError('Untrained venue')
    n = len(path)
    width = min(len(points),5)
    level = path[:,2]
    allowed = np.isfinite(path).all(1)
    # Invalid fixes do not vote. Use a finite intermediate before the final
    # validity mask to avoid an undefined complex division in those frames.
    current = np.where(allowed,path[:,0]+1j*path[:,1],0j)
    hist = np.cumsum(steps)
    reset = (np.r_[True,level[1:]!=level[:-1]] | ~allowed)
    start = np.maximum.accumulate(np.where(reset,np.arange(n),0))
    same = (level[:,None]==points[:,2]) & allowed[:,None]
    prob = np.where(same,prob,0.)
    # Select probable clusters only. No re-normalization on an unlikely level.
    ix = np.argpartition(-prob,width-1,axis=1)[:,:width]
    weight = np.take_along_axis(prob,ix,axis=1)
    z = points[:,0]+1j*points[:,1]
    source = z[ix]
    anchors = []
    scores = []
    for lag in (0,4,8,12,16):
        j = np.arange(n)-lag
        k = np.maximum(j,0)
        shift = hist-hist[k]
        valid = j>=start
        if lag:
            valid &= np.max(np.abs(prob[k]-prob[np.minimum(n-1,k+4)]),axis=1)>1.e-7
        anchors.append(source[k]+shift[:,None])
        scores.append(weight[k]*valid[:,None])
    proposals = np.stack(anchors,axis=1)
    score = np.stack(scores,axis=1)
    count = (score.sum(axis=2)>0).sum(1)
    out = np.zeros(n,complex)
    trust = np.zeros(n)
    for i in range(0,n,256):
        sl = slice(i,i+256)
        base = current[sl]
        q = proposals[sl].reshape(len(base),-1)
        x = np.column_stack((base,q))
        w = score[sl].reshape(len(base),-1)
        distance = abs(x[:,:,None]-q[:,None,:])
        evidence = np.exp(-.5*(distance/4.)**2)*w[:,None,:]
        hits = evidence.sum(2)
        active = (evidence.reshape(len(base),x.shape[1],5,width).sum(3)>.045).sum(2)
        # A distant estimate requires agreement over at least three 2s blocks.
        r = abs(x-base[:,None])
        valid = (r<=10.) | (active>=3)
        prior = .22+.78/(1.+(r/9.)**2)
        best = np.argmax(hits*prior*valid,axis=1)
        row = np.arange(len(base))
        chosen = hits[row,best]
        loc = (evidence[row,best]*q).sum(1)/np.maximum(1.e-10,chosen)
        strength = chosen/np.maximum(count[sl],1)
        confidence = np.clip((strength-.05)/.30,0.,1.)*np.clip((count[sl]-1)/2.,0.,1.)
        delta = loc-base
        confidence = np.where((abs(delta)>10.) & (active[row,best]<3),0.,confidence)
        out[sl] = np.where(allowed[sl],delta,0.)
        trust[sl] = np.where(allowed[sl],confidence,0.)
    return out,trust


def shift(path,delta,trust,t,t0,ref):
    from heading_drift.stable import stable
    out = path.copy()
    out[:,:2] += np.c_[delta.real,delta.imag]*trust[:,None]
    return stable(out,t,t0,ref)
