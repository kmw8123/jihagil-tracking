"""Learned candidate evidence and a same-floor causal transition filter."""
from dataclasses import dataclass
import numpy as np
from scipy import sparse, optimize
from scipy.sparse.csgraph import dijkstra
from scipy.special import expit
from signal_sequence import history
from recovery_map import align, controller, response
from local_radio17 import model as local
from altitude_transfer.pressure import require
from route_transfer.online import cap

ARMS = ('weak_hybrid', 'diffuse', 'raw', 'adaptive')


def obs(w, keys):
    require(set(w) == set(local.FIELDS), 'Only sensor streams')
    radio = history.streams(w, 'full', keys)[0].astype(float)
    wifi = history.unit(np.maximum(radio - 4., 0.) ** 1.45)
    p = np.r_[0j, np.cumsum(w['v'])]
    step = p[1:] - p[np.maximum(np.arange(len(p)-1)-5, 0)]
    return (wifi, w['mag'].astype(float), w['valid'].astype(float),
            step / np.maximum(1., abs(step)))


def support(z, f):
    """Join only consecutive, supported, same-floor survey points."""
    grid = np.column_stack([np.rint(z.real), np.rint(z.imag), f])
    ids = np.full(len(z), -1, int)
    valid = np.isfinite(f) & np.isfinite(z)
    nodes, ids[valid] = np.unique(grid[valid], axis=0, return_inverse=True)
    n = len(nodes)
    if not n:
        raise ValueError('No surveyed positions')
    good = valid[1:] & valid[:-1] & (f[1:] == f[:-1]) & (abs(np.diff(z)) <= 2.)
    edge = np.column_stack([ids[:-1][good], ids[1:][good]])
    ij = np.unique(np.sort(edge, axis=1), axis=0)
    i, j = ij[ij[:,0] != ij[:,1]].T
    point = nodes[:,0] + 1j*nodes[:,1]
    adj = sparse.csr_matrix((abs(point[i]-point[j]), (i,j)), shape=(n,n))
    a, b, lengths = [], [], []
    for start in range(0,n,128):
        ends = np.arange(start, min(n,start+128))
        d = dijkstra(adj, directed=False, indices=ends, limit=3.25)
        h, k = np.where(np.isfinite(d))
        a.append(h + start)
        b.append(k)
        lengths.append(d[h,k])
    return nodes[:,2], point, ids, np.concatenate(a), np.concatenate(b), np.concatenate(lengths)


@dataclass
class Layer:
    z: np.ndarray
    h: np.ndarray
    k: np.ndarray
    length: np.ndarray
    delta: np.ndarray
    wifi: np.ndarray
    field: np.ndarray
    spread: np.ndarray
    valid: np.ndarray
    direction: np.ndarray
    neighbours: object


def train_map(rows):
    keys = history.channels(rows)
    data, positions, floors = [], [], []
    for row in rows:
        z, f = align.locations(row)
        positions.extend([z, [0j]])
        floors.extend([f, [np.nan]])
        x = obs({k:row[k] for k in local.FIELDS}, keys)
        data.append([np.concatenate([q, np.zeros_like(q[:1])]) for q in x])
    f, z, ids, h, k, d = support(np.concatenate(positions), np.concatenate(floors))
    n = len(z)
    mask = ids >= 0
    wifi, field, valid, direction = [np.concatenate(x)[mask] for x in zip(*data)]
    assign = sparse.csr_matrix((np.ones(mask.sum()),(ids[mask],np.arange(mask.sum()))),
                               shape=(n, int(mask.sum())))
    neighbourhood = sparse.csr_matrix((np.exp(-.5*(d/1.2)**2), (h,k)), shape=(n,n))
    op = neighbourhood @ assign
    def avg(x, ok):
        den = np.maximum((op @ ok),1.e-9)
        return (op @ (x * ok[:,None])) / den[:,None]
    mean = avg(field,valid)
    sd = np.sqrt(np.maximum(0., avg(field*field,valid)-mean*mean))
    ref = history.unit(avg(wifi, (np.max(wifi,axis=1)>0).astype(float)))
    seen = (op @ valid) > 0.
    axis = (op @ (direction**2)) / np.maximum(1.e-9, op @ abs(direction)**2)
    graph = {}
    for level in np.unique(f):
        take = f == level
        ix = np.flatnonzero(take)
        to_local = np.full(n,-1,int)
        to_local[ix] = np.arange(len(ix))
        sel = take[h]
        a, b, cost = to_local[h[sel]], to_local[k[sel]], d[sel]
        require((b >= 0).all(), 'Floor crossed')
        delta = z[ix][b] - z[ix][a]
        near = sparse.csr_matrix((np.ones(len(a)),(a,b)),shape=(len(ix),len(ix)))
        graph[level] = Layer(z[ix],a,b,cost,delta,ref[ix],mean[ix],sd[ix],seen[ix],axis[ix],near)
    return keys, graph


def evidence(layer, x, j):
    wifi, field, valid, motion = (v[j] for v in x)
    w = layer.wifi @ wifi
    has = (w > 0.)
    m = valid * layer.valid
    d = abs(field - layer.field)
    q = np.linalg.norm(d,axis=1)
    scaled = np.linalg.norm(d / (layer.spread+5.),axis=1)
    turn = (layer.direction.conj()*motion**2).real
    return np.column_stack([w, w*w, has, m*np.exp(-q/13.), m*np.exp(-scaled/2.),
                            m*np.exp(-d[:,0]/10.),m*np.exp(-d[:,1]/10.),m*np.exp(-d[:,2]/10.),
                            m,turn,turn*w,turn*m*np.exp(-q/13.),m*w*np.exp(-q/13.)])


def training_samples(rows):
    for i, w in enumerate(rows):
        keys, graph = train_map(rows[:i]+rows[i+1:])
        descriptors = obs({k:w[k] for k in local.FIELDS},keys)
        ticks = w['t'].searchsorted(w['mark'][1:,0],side='right')-1
        for j, target, floor in zip(ticks,w['z'][1:],w['mark'][1:,3],strict=True):
            if floor not in graph:
                continue
            layer = graph[floor]
            dist = abs(target-layer.z)
            pos = np.flatnonzero(dist<=3.)
            neg = np.flatnonzero(dist>=7.)
            if not len(pos) or not len(neg):
                continue
            # Uniform total weight per landmark and class, including large floors.
            take = np.r_[pos,neg]
            weights = np.r_[np.full(len(pos),.5/len(pos)),np.full(len(neg),.5/len(neg))]
            yield evidence(layer, descriptors, j)[take], (dist[take]<=3.).astype(float), weights


def learn(groups):
    cases = [s for rows in groups.values() for s in training_samples(rows)]
    X, y, w = (np.concatenate(q) for q in zip(*cases))
    require(np.isfinite(X).all() and abs(w.sum()-len(cases))<1.e-6, 'Empty evidence')
    X = np.column_stack([np.ones(len(y)),X])
    def objective(a):
        score = X @ a
        diff = w*(expit(score)-y)
        # Intercept is free. Fixed regularization, no validation selection.
        return float(w @ (np.logaddexp(0.,score)-score*y) + .5*a[1:]@a[1:]), X.T@diff + np.r_[0.,a[1:]]
    fit = optimize.minimize(objective,np.zeros(X.shape[1]),jac=True,method='BFGS',
                            options=dict(gtol=1.e-6,maxiter=200))
    require(np.linalg.norm(fit.jac,np.inf)<1.e-4, 'Unconverged classifier')
    return dict(weights=fit.x.round(10).tolist(), landmarks=len(cases), pairs=len(y),
                training_loss=round(float(fit.fun)/len(cases),6))


def advance(layer, previous, emission, origin, step):
    """Probability flow uses surveyed graph edges and no route/destination hints."""
    distance = abs(layer.z-origin)
    anchor = np.exp(-.5*(distance/5.)**2)
    # Weak global re-entry prevents a missed corridor from becoming irreversible.
    restart = .90*anchor/max(1.e-12,anchor.sum()) + .10/len(anchor)
    if previous is None:
        prior = restart
    else:
        if step is None:
            cost = .5*(layer.length/1.25)**2
        else:
            cost = .5*(abs(layer.delta-step)/.78)**2 + .16*(layer.length-abs(step))**2
        k = np.exp(-cost)
        norm = np.bincount(layer.h,k,minlength=len(previous))
        flow = np.bincount(layer.k, (previous/norm)[layer.h]*k, minlength=len(previous))
        prior = .97*flow + .03*restart
    score = prior * np.exp(.36*np.clip(emission,-5.,5.)-.12*np.minimum(distance/6.,3.)**2)
    return score/score.sum()


def display(layer, belief):
    mass = layer.neighbours @ belief
    i = int(np.argmax(mass))
    ix = layer.neighbours.indices[layer.neighbours.indptr[i]:layer.neighbours.indptr[i+1]]
    return (belief[ix] @ layer.z[ix])/mass[i], float(np.clip((mass[i]-.45)/.45,0.,1.))


def predict(b,w,model,weights,coef):
    require(set(w)==set(local.FIELDS) and len(b)==len(w['t']), 'Unlabelled stream only')
    keys, graph = model
    x = obs(w,keys)
    fit = np.asarray(weights)
    a = np.asarray(coef)
    u = response.features(w) @ (a[:,0]+1j*a[:,1])
    u = u/np.maximum(1.,abs(u)/1.5)
    velocity = dict(diffuse=None, raw=w['v'], adaptive=u)
    prop = {k:b.copy() for k in velocity}
    last = None
    for i, row in enumerate(b):
        if not np.isfinite(row).all() or row[2] not in graph:
            last = None
            continue
        if last!=row[2]:
            last = row[2]
            count = 0
            states = {k:None for k in velocity}
            run = {k:0 for k in velocity}
            ref = {}
            layer = graph[last]
        here = complex(*row[:2])
        if count%2==0:
            emission = fit[0] + evidence(layer,x,i) @ fit[1:]
        for k,v in velocity.items():
            if count%2==0:
                step = None if v is None or count==0 else v[i-1]+v[i]
                states[k] = advance(layer,states[k],emission,here,step)
                z, trust = display(layer,states[k])
                coherent = count>0 and abs(ref[k][0]-z)<3.
                run[k] = run[k]+1 if coherent else 1
                ref[k] = z, trust
            else:
                z, trust = ref[k]
                z += (0j if v is None else v[i])
                ref[k] = z, trust
            strength = .70*trust*min(1.,max(0.,(run[k]-2)/4.))
            proposal = here + strength*cap(z-here,22.)
            prop[k][i,:2] = proposal.real, proposal.imag
        count += 1
    return {k:controller.show(b,q) for k,q in prop.items()}, u
