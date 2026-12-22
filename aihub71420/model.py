"""One independent scan at a time, known site only. Never condition on true zone."""
from dataclasses import dataclass

import numpy as np
from scipy import sparse as sp
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import normalize

from .frozen import rerank


@dataclass
class Signals:
    rssi: sp.csr_matrix
    rtt: sp.csr_matrix
    magnitude: np.ndarray

    @classmethod
    def read(cls, d):
        # No SSID, coordinates, device, absolute pressure, time or trajectory features.
        def make(key, values):
            return sp.csr_matrix((values, d[key+'_ix'], d[key+'_ptr']),
                                 shape=(len(d['mag']),int(d['width'])))
        # slot_signal.features.events uses +104 dB for an age-zero scan.
        power = np.maximum(d['rss_val'] + 104., 0.)
        wifi = make('rss', power).copy()
        wifi.eliminate_zeros()
        dist = np.where(d['rtt_sd'] <= 5., d['rtt_val'], 0.)
        rtt = make('rtt',dist).copy()
        rtt.eliminate_zeros()
        return cls(wifi, rtt, np.linalg.norm(d['mag'], axis=1))

    def take(self, j):
        return Signals(self.rssi[j], self.rtt[j], self.magnitude[j])


def encode(signal):
    # signal_path.survey.encode with only the current event. No cross-row memory.
    active = np.asarray((signal >= 7.).sum(1)).ravel() >= 2
    radio = signal.copy()
    radio.data = np.maximum(radio.data-5.,0.) ** 1.4
    radio.eliminate_zeros()
    return normalize(radio, copy=False).multiply(active[:,None]).tocsr()


def present(a):
    b = a.copy()
    b.data[:] = 1.
    return b


def fit_atlas(s, labels, points):
    p, inv = np.unique(labels, return_inverse=True)
    pool = sp.csr_matrix((np.ones(len(labels),np.float32), (inv.ravel(),np.arange(len(labels)))),
                         shape=(len(p), len(labels)))
    size = np.bincount(inv.ravel())[:,None]
    # Slot inclusion and reliability use only training observations.
    freq = np.asarray((s.rssi>0).sum(0)).ravel()
    usable = np.flatnonzero(freq >= 2)
    if len(usable) == 0:
        raise ValueError('No repeated access point in training')
    power = s.rssi[:,usable].tocsr()
    atlas = normalize((pool @ encode(power)).toarray())
    counts = (pool @ present(power)).toarray()
    denom = counts.clip(1.)
    mean = (pool @ power).toarray() / denom
    var = (pool @ power.power(2)).toarray() / denom - mean**2
    # Estimate variance across training scans. Shrink low counts toward 6 dB noise.
    spread = np.sqrt((np.maximum(var,0)*counts+36.*4)/(counts+4)+4.)
    rslots = np.flatnonzero(np.asarray((s.rtt>0).sum(0)).ravel() >= 2)
    rtt = s.rtt[:,rslots]
    rcount = (pool @ present(rtt)).toarray()
    rmean = (pool @ rtt).toarray() / rcount.clip(1.)
    mag = np.zeros((len(p),3),'f4')
    order = np.argsort(inv.ravel(), kind='stable')
    for i,j in enumerate(np.split(order,np.cumsum(size.ravel())[:-1])):
        u = s.magnitude[j]
        u = u[(u>1)&(u<500)&np.isfinite(u)]
        if len(u):
            mag[i] = np.percentile(u,[20,50,80])
    return dict(slots=usable, xy=points[p].copy(), atlas=atlas, mean=mean, spread=spread,
                prob=(counts/size).astype('f4'), rslots=rslots, rmean=rmean, mag=mag)


def padded(q):
    width = max(1,int(np.diff(q.indptr).max(initial=0)))
    # Reduce in float64 so padding from other rows cannot change tree branches.
    vals = np.zeros((q.shape[0],width),'f8')
    col = np.zeros_like(vals,dtype=int)
    j = np.repeat(np.arange(len(vals)),np.diff(q.indptr))
    k = np.arange(len(j)) - q.indptr[j]
    vals[j,k] = q.data
    col[j,k] = q.indices
    return vals[:,None,:],col[:,None,:]


def candidates(a, s):
    power = s.rssi[:,a['slots']].tocsr()
    cos = encode(power) @ a['atlas'].T
    n, width = len(cos), min(24,cos.shape[1])
    best = np.argpartition(-cos,width-1,axis=1)[:,:width]
    take = np.take_along_axis
    best = take(best,np.argsort(-take(cos,best,1),axis=1,kind='stable'),1)
    sim = take(cos,best,1)
    xy = a['xy'][best]
    vals,cols = padded(power)
    index = (best[:,:,None],cols)
    prob = a['prob'][index]
    mean = a['mean'][index]
    sigma = a['spread'][index]
    seen = (vals > 0)
    common = (mean > 0)&seen
    num = common.sum(2)
    mass = (prob*common).astype('f8')
    total = mass.sum(2)
    delta = (vals - mean)*common
    bias = delta.sum(2) / num.clip(1)
    centered = (delta-bias[:,:,None])*common
    ne = (a['prob'].sum(1)[best]-total).clip(0.)
    absmag = s.magnitude[:,None]
    ref = a['mag'][best]
    mag = np.where((absmag>1)&(ref[:,:,1]>0), abs(absmag-ref[:,:,1]), np.nan)
    magdev = mag/(4.+(ref[:,:,2]-ref[:,:,0]))
    rnum = np.zeros_like(sim)
    rdist = np.full_like(sim,np.nan)
    if len(a['rslots']):
        rv,rc = padded(s.rtt[:,a['rslots']].tocsr())
        rm = a['rmean'][best[:,:,None],rc]
        rcov = (rm>0)&(rv>0)
        rnum = rcov.sum(2)
        rdist = np.where(rnum>0,(abs(rv-rm)*rcov).sum(2)/rnum.clip(1), np.nan)
    # All candidate comparisons are derived from one query and the training atlas.
    # None of the features identify the target point or true test zone.
    columns = [sim, sim-sim[:,:1], num, num/seen.sum(2).clip(1), total,
               total/seen.sum(2).clip(1),ne,
               (common*np.log(prob+.03)).sum(2,dtype='f8')/num.clip(1), abs(bias),
               np.abs(delta).sum(2)/num.clip(1), np.abs(centered).sum(2)/num.clip(1),
               (np.abs(centered/sigma)*mass).sum(2)/total.clip(.01),
               (np.minimum(abs(delta)/sigma,5.)*mass).sum(2)/total.clip(.01),
               ((abs(delta)<=4)&common).sum(2)/num.clip(1),
               (vals*(~common)).sum(2)/vals.sum(2).clip(1.),
               mag,magdev,rnum,rdist]
    return sim,xy,np.stack(columns,2).astype('f4')


def target(truth, xy):
    region = xy[:,:,0]==truth[:,None,0]
    d2 = np.sum((xy[:,:,1:]-truth[:,None,1:])**2,axis=2)
    return region * np.exp(-.5*d2/1.8**2)


def train(s, d, train_ix):
    # Fit a local match score by cross-fitting whole training days.
    rng = np.random.default_rng(71420)
    days = np.unique(d['day'][train_ix])
    if len(days) < 2:
        raise ValueError('Need at least two training dates')
    x, y = [], []
    for held in np.array_split(days,min(3,len(days))):
        mask = np.isin(d['day'][train_ix],held)
        refs, q = train_ix[~mask], train_ix[mask]
        refs = refs[~np.isin(d['sig'][refs],d['sig'][q])]
        a = fit_atlas(s.take(refs), d['pid'][refs], d['points'])
        q = rng.choice(q,min(4000,len(q)),replace=False)
        for i in range(0,len(q),256):
            j = q[i:i+256]
            sim, xy, feats = candidates(a,s.take(j))
            good = sim[:,0]>0
            x.append(feats[good].reshape(-1,feats.shape[-1]))
            y.append(target(d['points'][d['pid'][j]],xy)[good].ravel())
    model = HistGradientBoostingRegressor(max_iter=85,max_leaf_nodes=15,
              learning_rate=.095,min_samples_leaf=32,l2_regularization=3.,
              early_stopping=False,random_state=71420)
    model.fit(np.vstack(x),np.concatenate(y))
    return model, fit_atlas(s.take(train_ix),d['pid'][train_ix],d['points'])


def frozen_position(sim,xy):
    # Rank zones by best Wi-Fi match. Compare metric distances only inside the predicted zone.
    out = xy[:,0].copy()
    valid = (xy[:,:,0]==out[:,None,0]) & (sim>0)
    for k in np.unique(valid.sum(1)):
        i = np.where(valid.sum(1)==k)[0]
        if k == 0:
            out[i] = np.nan
            continue
        a = sim[i][valid[i]].reshape(-1,k)
        b = xy[i][valid[i]].reshape(-1,k,3)[:,:,1:]
        out[i,1:] = rerank(a,b,b[:,0])
    return out


def peak(weight,xy):
    # Select a local density peak. No distance or coordinate averaging across zones.
    same = xy[:,:,None,0]==xy[:,None,:,0]
    delta = xy[:,:,None,1:]-xy[:,None,:,1:]
    kernel = np.exp(-.5*np.sum(delta*delta,axis=3)/3.**2)*same
    density = np.einsum('bij,bj->bi',kernel,weight)
    mode = density.argmax(axis=1)
    idx = np.arange(len(mode))
    w = kernel[idx,mode]*weight
    loc = xy[idx,mode].copy()
    loc[:,1:] = np.einsum('bi,bij->bj',w/w.sum(1,keepdims=True).clip(1.e-9),xy[:,:,1:])
    return loc


def predict(model, atlas, scans):
    sim, xy, x = candidates(atlas, scans)
    existing = frozen_position(sim,xy)
    score = np.maximum(model.predict(x.reshape(-1,x.shape[-1])).reshape(sim.shape),0.)
    score[sim<=0] = 0.
    # Same train-only candidate set as the existing head. Anchor ties with frozen output.
    out = {'cosine':xy[:,0].copy(), 'frozen':existing}
    prior = np.exp(-.5*np.sum((xy[:,:,1:]-existing[:,None,1:])**2,axis=2)/9.)
    prior = np.nan_to_num(prior)*(xy[:,:,0]==existing[:,None,0])
    for name, sharpness, mix in [('local',1.,0.),('sharp',2.,0.),('fusion',1.,.6)]:
        weights = (score**sharpness)*(1+mix*prior)
        pred = peak(weights,xy)
        empty = weights.sum(1)==0
        pred[empty] = existing[empty]
        out[name] = pred
    for v in out.values():
        v[sim[:,0]<=0] = np.nan
    return out
