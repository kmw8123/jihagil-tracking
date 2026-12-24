"""One kernel ridge output per surveyed horizontal point. No survey grid."""
from collections import deque
from hashlib import sha256

import numpy as np
from scipy.linalg import solve
from signal_sequence import history
from survey_reverse.train import reverse
from altitude_transfer.pressure import require

ARMS = ('radio','fused')
FIELDS = ('t','v','mag','valid','time','source','kind','db','age')


def inputs(w,n):
    """Expose only sensor channels received by this prefix."""
    t = w['t'][:n]
    require(0<len(t)==n and not {'mark','z','POSI'}&set(w),'Only unlabeled development input')
    seen = w['time']<=t[-1]
    return {k:w[k][:n] if k in FIELDS[:4] else w[k][seen] for k in FIELDS}


def features(w,floor,keys,ticks):
    """Both arrays have fixed width for the current site across all floors."""
    x = history.encode(w,w['v'],floor,ticks,keys,'full')
    wifi = (x['wifi_unit']*np.sqrt([.65,.25,.10])[None,:,None]).reshape(len(ticks),-1)
    movement = np.hstack([np.sqrt(scale)*x[k] for k,scale in
                          [('ab',.45),('variation',.30),('direction',.25)]])
    require(np.isfinite(wifi).all() and np.isfinite(movement).all(),'Invalid feature')
    return wifi.astype('f8'),movement.astype('f8')


def kernel(a,b):
    def rbf(x,y,scale):
        d = (x*x).sum(1)[:,None]+(y*y).sum(1)[None,:]-2*(x@y.T)
        return np.exp(-scale*np.maximum(d,0.))
    r = rbf(a[0],b[0],2.5)
    m = rbf(a[1],b[1],1.5)
    return dict(radio=r,fused=.6*r*m+.3*r+.1*m)


def ridge(data,z):
    points = np.unique(z)
    require(len(points)>0 and np.isfinite(z).all() and all(len(x)==len(z) for x in data),'Reference rows')
    y = np.exp(-.5*(abs(z[:,None]-points)/3.)**2)
    coefficients = {}
    for name,k in kernel(data,data).items():
        k.flat[::len(k)+1] += .4
        alpha = solve(k,y,assume_a='pos',check_finite=True)
        np.testing.assert_allclose(k@alpha,y,atol=1.e-8,rtol=0.)
        coefficients[name] = alpha
    return dict(data=data,z=points,weights=coefficients)


def atlas(rows,digest):
    keys = history.channels(rows)
    require(len(keys[0])>0 and len(keys[1])==0,'Wi-Fi scope')
    chunks = []
    for w in rows:
        y = w['mark'][1:]
        ix = w['t'].searchsorted(y[:,0],side='right')-1
        require(ix.min()>=0 and np.all(y[:,0]-w['t'][ix]<=.501) and
                np.array_equal(w['f'][ix],y[:,3]),'Survey label correspondence')
        rev = reverse(w)
        for obs,j in ((w,ix),(rev,len(w['t'])-1-ix)):
            r,m = features(obs,obs['f'],keys,j)
            chunks.append((y[:,3],w['z'][1:],r,m))
    f,z,r,m = [np.concatenate(values,axis=0) for values in zip(*chunks,strict=True)]
    nets = {}
    for floor in np.unique(f):
        use = f==floor
        net = ridge((r[use],m[use]),z[use])
        nets[floor] = net
        for name in ARMS:
            a = net['weights'][name]
            digest.update(np.array(a.shape,dtype='<i8').tobytes())
            digest.update(np.rint(a*1.e7).astype('<i8').tobytes())
    counts = dict(surveys=len(rows),measured=len(f)//2,training=len(f),floors=len(nets),
                  outputs=sum(len(v['z']) for v in nets.values()))
    return (keys,nets),counts


def train(groups):
    h = sha256()
    totals = {}
    models = {}
    for s,rows in groups.items():
        models[s],counts = atlas(rows,h)
        for k,n in counts.items():
            totals[k] = totals.get(k,0)+n
    return models,dict(counts=totals,numeric_hash=h.hexdigest())


def centroid(predicted,points,prior):
    require(predicted.shape==(len(prior),len(points)) and np.isfinite(predicted).all()
            and np.isfinite(points).all() and np.isfinite(prior).all(),'Point scores')
    score = np.maximum(np.round(predicted,7),0.)
    nearby = np.exp(-.5*(abs(prior[:,None]-points)/8.)**2)
    mass = score**3*nearby
    denom = mass.sum(1)
    mass /= denom.clip(1.e-12)[:,None]
    z = (mass*points).sum(1)
    width = np.sqrt((mass*abs(z[:,None]-points)**2).sum(1))
    keep = ((score*nearby).max(1)>=.15)&(width<=5.)&(denom>1.e-12)
    return np.where(keep,z-prior,np.nan+1j*np.nan)


def estimate(w,base,atlas):
    require(set(w)==set(FIELDS) and len(base)==len(w['t']),'No marker features')
    keys,nets = atlas
    valid = np.isfinite(base).all(1)
    f = np.where(valid,base[:,2],np.nan)
    query = features(w,f,keys,np.arange(len(f)))
    prior = base[:,0]+1j*base[:,1]
    out = {k:np.full(len(f),np.nan+1j*np.nan) for k in ARMS}
    for floor,net in nets.items():
        ix = np.flatnonzero(f==floor)
        for start in range(0,len(ix),256):
            b = ix[start:start+256]
            part = tuple(x[b] for x in query)
            evidence = ((part[0]!=0).any(1)|(part[1]!=0).any(1))
            for name,k in kernel(part,net['data']).items():
                use = evidence if name=='fused' else (part[0]!=0).any(1)
                corrections = centroid(k@net['weights'][name],net['z'],prior[b])
                out[name][b[use]] = corrections[use]
    return out


def cap(z,limit):
    return z*min(1.,limit/max(abs(z),1.e-10))


def display(base,proposal):
    require(base.shape==(len(proposal),3),'Screen alignment')
    queue = deque(maxlen=4)
    out = base.copy()
    previous = last = None
    age = 12
    votes = 0
    for i,q in enumerate(base):
        if not np.isfinite(q).all():
            age = 0
            queue.clear()
            continue
        if last is not None and (last+1!=i or q[2]!=base[last,2]):
            queue.clear()
            age = 0
        queue.append(proposal[i])
        here = complex(*q[:2])
        target = here
        if age>=12:
            evidence = [v for v in queue if np.isfinite(v)]
            if len(evidence)>=3:
                mean = sum(evidence)/len(evidence)
                if max(abs(v-mean) for v in evidence)<=2.5:
                    target += cap(.55*mean,4.)
                    votes += 1
        if previous is None:
            previous = here
        else:
            previous += cap(target-previous,1.5*(i-last))
        out[i,:2] = previous.real,previous.imag
        last = i
        age += 1
    return out,votes
