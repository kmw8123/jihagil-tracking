"""All-floor kernel regression and finite-lag forward messages on measured points."""
from hashlib import sha256
import numpy as np
from scipy.linalg import solve
from altitude_transfer.pressure import require
from yaw_anchor.motion import reverse
from local_radio17 import model

ARMS = ('single','dynamic','joint','steady')
LAGS = (4,8,16)


def fit_site(rows,old):
    """All floors share one fit, but references are physical survey points only."""
    keys,maps = old
    labels = np.concatenate([np.tile(w['mark'][1:,3],2) for w in rows])
    at = np.concatenate([np.tile(w['z'][1:],2) for w in rows])
    # The old solver concatenated forward/reverse pairs before grouping by floor.
    level = np.concatenate([np.full(len(net['z']),f) for f,net in maps.items()])
    centers = np.concatenate([net['z'] for net in maps.values()])
    data = tuple(np.vstack([net['data'][j] for net in maps.values()]) for j in range(2))
    order = np.concatenate([np.flatnonzero(labels==f) for f in maps])
    target = (labels[order,None]==level)*np.exp(-.5*(abs(at[order,None]-centers)/3.)**2)
    gram = model.kernel(data,data)['fused']
    gram.flat[::len(gram)+1] += .4
    offset = 0
    for f,net in maps.items():
        n = len(net['data'][0])
        r = slice(offset,offset+n)
        np.testing.assert_allclose(gram[r,r]@net['weights']['fused'],target[r,level==f],
                                   atol=1.e-8,rtol=0.)
        offset += n
    alpha = solve(gram,target,assume_a='pos')
    np.testing.assert_allclose(gram@alpha,target,rtol=0.,atol=1.e-8)
    geometry = space(centers,level)
    return dict(keys=keys,data=data,alpha=alpha,geometry=geometry)


def train(groups,old):
    result = {}
    h = sha256()
    n = m = 0
    for s,rows in groups.items():
        net = result[s] = fit_site(rows,old[s])
        a = net['alpha']
        n += len(a)
        m += a.shape[1]
        h.update(np.array(a.shape,dtype='<i8').tobytes())
        h.update(np.rint(a*1.e7).astype('<i8').tobytes())
    return result,dict(observations=n,points=m,hash_numeric=h.hexdigest())


def space(z,f):
    """Mild density penalty avoids multiplying support at near-coincident landmarks."""
    require(z.ndim==1 and z.shape==f.shape and len(z)>0 and np.isfinite(z).all()
            and np.isfinite(f).all(),'Survey support')
    d = abs(z[:,None]-z)
    same = f[:,None]==f
    density = ((np.exp(-.5*(d/2.)**2)*same).sum(1))**-.5
    return z,f,density,d,np.unique(f)


def scores(w,base,net):
    require(set(w)==set(model.FIELDS) and base.shape==(len(w['t']),3),'Only scrubbed inputs')
    values = model.features(w,base[:,2],net['keys'],np.arange(len(base)))
    out = np.zeros((len(base),net['alpha'].shape[1]))
    for start in range(0,len(out),256):
        r = slice(start,start+256)
        x = tuple(a[r] for a in values)
        active = (x[0]!=0).any(1)|(x[1]!=0).any(1)
        out[r] = np.round(model.kernel(x,net['data'])['fused']@net['alpha'],7)*active[:,None]
    return np.maximum(out,0.)


def transition(z,f,trail,t,history):
    """Advect prior masses by inertial movement. New modes retain nonzero support."""
    pairs = [(lag,history[t-lag]) for lag in LAGS if t-lag in history]
    if not pairs:
        return 1.
    drift = np.array([trail[t]-trail[t-lag] for lag,_ in pairs])
    ix = np.stack([row[0] for _,row in pairs])
    mass = np.stack([row[1] for _,row in pairs])
    sigma = np.array([3.+lag*.16 for lag,_ in pairs])
    centers = z[ix]+drift[:,None]
    affinity = np.exp(-.5*(abs(z[:,None,None]-centers)/sigma[:,None])**2)
    affinity *= np.where(f[:,None,None]==f[ix],1.,.12)
    return .08+(affinity*mass).sum((1,2))/len(pairs)


def posterior(score,base,v,geometry):
    z,f,density,_,_ = geometry
    n = len(base)
    require(score.shape==(n,len(z)) and np.isfinite(score).all() and (score>=0.).all()
            and v.shape==(n,) and np.isfinite(v).all(),'Incompatible evidence')
    trail = np.cumsum(v)
    current = np.zeros_like(score,dtype=float)
    dynamic = current.copy()
    history = {}
    for t,q in enumerate(base):
        history.pop(t-max(LAGS)-1,None)
        if not np.isfinite(q).all():
            history.clear()
            continue
        if score[t].max()<.04:
            continue
        near = np.exp(-.5*(abs(z-complex(*q[:2]))/9.)**2)
        # Nonzero global and cross-floor areas remain accessible at every update.
        p = score[t]**2.5*density*(.12+.88*near)*np.where(f==q[2],1.,.45)
        current[t] = p/p.sum()
        p *= transition(z,f,trail,t,history)
        dynamic[t] = p/p.sum()
        ix = np.argsort(-dynamic[t],kind='stable')[:8]
        history[t] = (ix,dynamic[t,ix])
    return current,dynamic


def goals(base,prob,score,geometry,allow_floor):
    z,f,_,d,levels = geometry
    level = base[:,2].copy()
    offset = np.zeros(len(base),complex)
    wins = prob@(levels[:,None]==f).T
    target = None
    streak = 0
    for t,q in enumerate(base):
        if not np.isfinite(q).all():
            target,streak = None,0
            continue
        if allow_floor:
            best = wins[t].argmax()
            winner = levels[best]
            strength = score[t,f==winner].max()
            if winner!=q[2] and wins[t,best]>=.8 and strength>=.16:
                streak = streak+1 if target==winner else 1
                target = winner
                if streak>=3:
                    level[t] = winner
            else:
                target,streak = None,0
        p = prob[t]*(f==level[t])
        peak = p.argmax()
        # Keep one local cluster. Do not place the user midway between distant modes.
        local = p*(d[peak]<=8.)
        mass = local.sum()
        if mass<=.35 or score[t,peak]<=.10:
            continue
        point = (z@local)/mass
        strength = min(1.,(mass-.35)/.35)*min(1.,(score[t,peak]-.10)/.12)
        offset[t] = model.cap(.72*strength*(point-complex(*q[:2])),7.)
    return offset,level


def screen(base,goals,steady=False):
    desired,levels = goals
    last = None
    previous = correction = moving = 0j
    out = base.copy()
    out[:,2] = levels
    for t,row in enumerate(base):
        if not np.isfinite(row).all():
            continue
        here = complex(*row[:2])
        if last is None:
            previous = here
        else:
            reset = t!=last+1 or levels[t]!=levels[last]
            if reset:
                correction = 0j
            rate = .42 if desired[t]!=0 else .18
            correction += model.cap(rate*(desired[t]-correction),.25 if steady else .60)
            step = model.cap(here+correction-previous,1.5*(t-last))
            if steady and not reset and reverse(moving,step):
                ordinary = here-complex(*base[last,:2])
                if not reverse(moving,ordinary):
                    step = model.cap(ordinary,1.5)
            previous += step
            moving = 0j if reset else step
        out[t,:2] = previous.real,previous.imag
        last = t
    return out


def infer(w,base,net):
    likelihood = scores(w,base,net)
    geo = net['geometry']
    current,dynamic = posterior(likelihood,base,w['v'],geo)
    shared = goals(base,dynamic,likelihood,geo,True)
    out = dict(single=screen(base,goals(base,current,likelihood,geo,False)),
               dynamic=screen(base,goals(base,dynamic,likelihood,geo,False)),
               joint=screen(base,shared),steady=screen(base,shared,True))
    return out,(likelihood,current,dynamic)
