"""Train on cross-route examples and separate returns to the same survey location."""
from dataclasses import dataclass
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from . import sequence, survey, prepare
from .prepare import sv,dev
from uah_trial import calibration


@dataclass
class Reference:
    trail: sequence.Trail
    z: np.ndarray
    floor: np.ndarray

    def level(self,f):
        m = self.floor==f
        return Reference(self.trail.select(m),self.z[m],self.floor[m])


def union(items):
    if not len(items):
        raise ValueError('No reference routes')
    values = [np.concatenate([getattr(x.trail,k) for x in items])
              for k in ('tick','mag','line','q')]
    return Reference(sequence.Trail(*values),np.concatenate([x.z for x in items]),
                     np.concatenate([x.floor for x in items]))


def within_level(distance,change_ticks):
    # Require a complete same-level history after each observed arrival.
    if not len(distance):
        return np.zeros(0,bool)
    change = np.zeros(len(distance),bool)
    valid = change_ticks[(change_ticks>=0)&(change_ticks<len(distance))]
    change[valid] = True
    start = np.maximum.accumulate(np.where(change,np.arange(len(change)),0))
    return distance-distance[start]>=sequence.LAGS[-1]


def index(a,labels,origin):
    tags = survey.align(a['t'],labels,origin,a['relative'])
    z,f,q = tags
    args = [a[k] for k in ('field','relative','heading','quality')]
    query = sequence.profile(*args)
    valid = query.tick
    arrival = labels[1:,0][np.diff(labels[:,3])!=0.]
    same = within_level(np.cumsum(abs(a['relative'])),a['t'].searchsorted(arrival))
    select = (q[valid]>.30)&(valid%4==0)&same[valid]
    query = query.select(select)
    query = Reference(query,z[query.tick],f[query.tick])
    bank = []
    for reverse in (False,True):
        profile = sequence.profile(*args,atlas=tags,reverse=reverse)
        step = abs(a['relative'][profile.tick])
        # Suppress repeated copies of one long pause in the lookup table.
        keep = (step>.12)|(profile.tick%6==0)
        profile = profile.select(keep)
        bank.append(Reference(profile,z[profile.tick],f[profile.tick]))
    return query,union(bank)


def examples(samples,geometry_only):
    for pair,(query,_) in samples.items():
        other = union([v for k,(_,v) in samples.items() if k[0]!=pair[0]])
        # Some route pairs have no overlapping floors. Supplement every
        # fold with revisits separated by more than 90 s in that same log.
        # No data from its simultaneous twin is used for these comparisons.
        for revisiting,bank in [(False,other),(True,samples[pair][1])]:
            for level in range(4):
                x,y = query.level(level),bank.level(level)
                for i,j,features in sequence.batches(x.trail,y.trail,geometry_only):
                    if revisiting:
                        later = abs(x.trail.tick[i]-y.trail.tick[j])>180
                        i,j,features = i[later],j[later],features[later]
                    if not len(i):
                        continue
                    d = abs(x.z[i]-y.z[j])
                    score = .55*np.exp(-.5*(d/4.)**2)+.45*(d<=5.)
                    yield features,score


def fit(samples,geometry_only):
    rows = list(examples(samples,geometry_only))
    if not rows:
        raise ValueError('No survey overlaps or revisits')
    X,Y = [np.concatenate(col) for col in zip(*rows,strict=True)]
    if len(X)<1024 or not np.isfinite(X).all() or not np.isfinite(Y).all() or (Y>.5).sum()<50:
        raise ValueError('Survey overlap is insufficient for fitting')
    net = HistGradientBoostingRegressor(max_leaf_nodes=11,learning_rate=.08,max_iter=66,
          min_samples_leaf=90,l2_regularization=10.,random_state=16,early_stopping=False).fit(X,Y)
    return net,dict(samples=len(Y),near=int((Y>.5).sum()),width=X.shape[1])


def build(omit,origin):
    meta = dev.ready()
    samples = {}
    for p in sv.split(omit)[0]:
        cached = prepare.load(p)
        raw = calibration.load(p)
        # Use direct, uncalibrated survey motion. Even floating-point
        # cancellation from the fold-specific cached scale is excluded.
        turn = cached['turn']
        relative = abs(raw['v'])*np.exp(1j*(turn.cumsum()-.5*turn))
        data = dict(t=cached['t'],field=cached['field'],relative=relative,
                    heading=raw['v'],quality=raw['quality'])
        marks = dev.load(p,meta)['reference']
        samples[p] = index(data,marks,origin)
    bank = union([v for _,v in samples.values()])
    return samples,bank


def lookup(net,bank,trail,levels,geometry_only):
    n = len(levels)
    z = np.zeros((n,32),complex)
    prob = np.zeros((n,32))
    for level in range(4):
        y = bank.level(level)
        sub = trail.select(levels[trail.tick]==level)
        for i,j,features in sequence.batches(sub,y.trail,geometry_only):
            p = net.predict(features).clip(0.,1.)
            offsets = np.r_[0,np.flatnonzero(np.diff(i))+1,len(i)]
            for a,b in zip(offsets[:-1],offsets[1:],strict=True):
                tick = sub.tick[i[a]]
                best = a+np.argsort(-p[a:b],kind='stable')[:32]
                z[tick,:len(best)] = y.z[j[best]]
                prob[tick,:len(best)] = p[best]
    return z,prob


def query(field,relative,heading,quality,levels,bank,net,geometry_only=False):
    if len(levels)!=len(heading):
        raise ValueError('Mismatched query clock')
    trail = sequence.profile(field,relative,heading,quality)
    # Discard profiles reaching across a predicted change of level.
    distance = np.cumsum(abs(relative))
    safe = within_level(distance,np.flatnonzero(np.r_[True,np.diff(levels)!=0]))
    return lookup(net,bank,trail.select(safe[trail.tick]),levels,geometry_only)
