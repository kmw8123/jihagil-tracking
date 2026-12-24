"""One bidirectional alignment vote per measured training walk."""
import numpy as np
from sequence_match.samples import anchors
from signal_sequence import history
from survey_reverse.train import reverse
from local_radio17 import model as local
from altitude_transfer.pressure import require


def locations(w):
    """Training only. Integrate arc for approximate support where headings drifted."""
    old = anchors(w)
    labels = w['mark']
    cut = w['t'].searchsorted(labels[:,0],side='right')
    distance = np.r_[0.,abs(w['v']).cumsum()]
    z = np.zeros(len(w['t']),complex)
    f = np.full(len(z),np.nan)
    for j,(lo,hi) in enumerate(zip(cut,cut[1:])):
        if labels[j,3]==labels[j+1,3]:
            span = distance[hi]-distance[lo]
            part = (distance[lo+1:hi+1]-distance[lo])/span if span>.02 else np.arange(1,hi-lo+1)/(hi-lo)
            z[lo:hi] = w['z'][j]+part*(w['z'][j+1]-w['z'][j])
            f[lo:hi] = labels[j,3]
        z[hi-1] = w['z'][j+1]
        f[hi-1] = labels[j+1,3]
    ok = old['ok']&(old['error']<2.5)&(old['floor']==f)
    z[ok] += .55*(old['z'][ok]-z[ok])
    return z,f


def features(w,keys):
    t = np.arange(0,len(w['v']),2)
    path = np.r_[0j,np.cumsum(w['v'])]
    dist = np.r_[0.,np.cumsum(abs(w['v']))]
    v = path[t+1]-path[(t-7).clip(0)]
    prev = path[(t-7).clip(0)]-path[(t-15).clip(0)]
    dv = path[t+1]-path[(t-1).clip(0)]
    vec = lambda x: np.c_[x.real,x.imag]
    unit = lambda x: x/np.maximum(1.,abs(x))
    rel = unit(v)*unit(prev).conj()
    radio = history.streams(w,'full',keys)[0][t]
    wifi = history.unit(np.maximum(radio-4.,0.)**1.45)
    mag = w['mag'][t]
    usable = w['valid'][t,None]
    angle = np.tanh((mag-[45.,-10.,30.])/[22.,32.,20.])*1.9
    parts = [1.35*wifi, .64*vec(unit(v)), .42*vec(unit(dv)), .42*vec(rel),
             .50*usable*np.c_[np.sin(angle),np.cos(angle)],
             .44*np.minimum(1.6,dist[t+1]-dist[(t-1).clip(0)])[:,None]]
    for lag in (2,8):
        ix = (t-lag).clip(0)
        valid = usable & w['valid'][ix,None] & (t[:,None]>=lag)
        parts.append(.45*valid*np.tanh((mag-w['mag'][ix])/8.))
    x = np.hstack(parts).astype('f4')
    require(np.isfinite(x).all(),'Invalid signal pattern')
    return x


def train(rows):
    keys = history.channels(rows)
    data = []
    points = []
    layers = []
    back = []
    widths = []
    for w in rows:
        z,level = locations(w)
        for oriented,s in ((w,1),(reverse(w),-1)):
            a = features(oriented,keys)
            data.append(a)
            points.append(z[::2*s])
            layers.append(level[::2*s])
            back.append(np.arange(len(a)))
        widths.append(len(data[-1])+len(data[-2]))
    x = np.vstack(data)
    return dict(keys=keys,x=x,z=np.concatenate(points),floor=np.concatenate(layers),
                back=np.concatenate(back),cuts=np.r_[0,np.cumsum(widths)])


def consensus(z,cost):
    """Nearby support, not the number of adjacent frames, determines a cluster."""
    if not len(z):
        return complex(np.nan,np.nan),0.
    w = np.exp(-.4*(cost-cost.min()))
    close = abs(z[:,None]-z)<5.
    members = close@w
    best = int(np.argmax(members))
    ref = close[best]
    pos = (w[ref]@z[ref])/members[best]
    share = members[best]/w.sum()
    effective = members[best]/w[ref].max()
    strength = np.clip((share-.30)/.55,0.,1.)*np.clip((effective-1.)/1.3,0.,1.)
    return pos,float(strength)


def match(w,b,bank):
    require(set(w)==set(local.FIELDS) and len(b)==len(w['t']),'Only unlabelled sensor channels')
    q = features(w,bank['keys'])
    z,f,cuts = (bank[k] for k in ('z','floor','cuts'))
    x = bank['x']
    norm = .5*np.sum(x*x,axis=1)
    move1 = bank['back']>=1
    move2 = bank['back']>=2
    supported = np.isfinite(f)
    state = None
    p = np.full(len(q),np.nan+1j*np.nan)
    strength = np.zeros(len(q))
    for j in range(len(q)):
        # The similarity block precomputes independent dot products, never a
        # statistic over future timestamps. Only the current row is consumed.
        if j%32==0:
            block = np.zeros((32,q.shape[1]),'f4')
            tail = q[j:j+32]
            block[:len(tail)] = tail
            sim = block@x.T
        i = j*2
        if not np.isfinite(b[i]).all():
            state = None
            continue
        here = complex(*b[i,:2])
        level = b[i,2]
        on = f==level
        if not on.any():
            state = None
            continue
        dist = np.where(supported,np.minimum(16.,abs(z-here)),3.)
        if state is None:
            state = .42*dist
        else:
            a = np.where(move1,np.roll(state,1),1.e4)
            c = np.where(move2,np.roll(state,2)+.32,1.e4)
            state = np.minimum(np.minimum(state+.36,a),np.minimum(c,9.+.10*dist))
        emission = norm-np.round(sim[j%32],5)
        state = .982*state+emission+.007*dist+np.where(on,0.,np.where(supported,.60,.10))
        state -= state.min()
        scores = np.where(on,state,1.e4)
        choice = np.fromiter((a+scores[a:c].argmin() for a,c in zip(cuts,cuts[1:])),dtype=int)
        choice = choice[scores[choice]<9.]
        p[j],strength[j] = consensus(z[choice],scores[choice])
    return p,strength
