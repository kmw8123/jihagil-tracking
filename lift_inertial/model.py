"""Direction hypotheses from opposite acceleration pulses in a trailing buffer."""
from dataclasses import dataclass
from hashlib import sha256
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from .signals import HZ, WIDTH, require

G = 9.80665
MIN_LAG = HZ*2
MAX_LAG = HZ*30
THRESHOLD = .75
DIMS = 27


@dataclass(frozen=True)
class Hypotheses:
    index: np.ndarray
    sign: np.ndarray
    score: np.ndarray
    features: np.ndarray


def empty():
    return Hypotheses(np.empty(0,int),np.empty(0,int),np.empty(0),np.empty((0,DIMS)))


def pairs(bins):
    """One row per end tick with a candidate. Only preceding bins may be consulted."""
    require(bins.ndim==2 and bins.shape[1]==WIDTH,'Four magnitude summaries expected')
    n = len(bins)
    if n<MIN_LAG+2:
        return empty()
    valid = np.isfinite(bins).all(axis=1)
    med,spread,mean,std = np.where(valid[:,None],bins,0.).T
    x = .65*med+.35*mean
    smooth = (x[:-1]+x[1:])/2
    # Prefix sums are equivalent to a ring buffer. Missing bins veto the whole pair.
    missing = np.r_[0,np.cumsum(~valid)]
    rel = x-G
    noise = np.minimum(std,5.)
    def prefix(a):
        return np.r_[0.,np.cumsum(a,dtype=np.float64)]
    a,b,c,e = map(prefix,(rel,rel**2,noise,np.minimum(abs(rel),2.)))
    def centre(total,i,j):
        return (total[j-1]-total[i+3])/(j-i-4)
    chunks=[]
    lags = np.arange(MIN_LAG,MAX_LAG+1)
    for low in range(MIN_LAG,n-1,384):
        high = min(n-1,low+384)
        later = np.arange(low,high)
        first = later[:,None]-lags
        # Eligible acceleration pulses. Reject gross impacts only.
        possible = (first>=0)&(missing[first.clip(min=0)]==missing[later+2,None])
        j,k = np.nonzero(possible)
        if not len(j):
            continue
        i = first[j,k]
        j += low
        diff = smooth[i]-smooth[j]
        choose=(abs(diff)>.24)&(abs(smooth[i]-G)<2.5)&(abs(smooth[j]-G)<2.5)
        i,j = i[choose],j[choose]
        if not len(i):
            continue
        gravity = centre(a,i,j)
        direction = np.sign(diff[choose]).astype(int)
        left = direction*(smooth[i]-G-gravity)
        right = direction*(G+gravity-smooth[j])
        quiet = centre(c,i,j)
        inner = np.sqrt(np.maximum(0.,centre(b,i,j)-gravity**2))
        # The smaller pulse matters, a single shock does not imply a ride.
        strength = np.minimum(left,right)
        ok = (strength>.08)&(abs(gravity)<.85)
        if not ok.any():
            continue
        symmetry = strength/(.05+np.maximum(left,right))
        peak_noise = (noise[i]+noise[i+1]+noise[j]+noise[j+1])/4
        purity = np.exp(-2.5*quiet-1.1*peak_noise-2.*inner-.7*abs(gravity))
        quality = np.maximum(strength,0.)**.6*np.maximum(symmetry,0.)**.5*purity
        # Choose the strongest pair ending now. Never choose between different times.
        best = np.zeros(high-low)
        np.maximum.at(best,j[ok]-low,quality[ok])
        take = np.flatnonzero(ok & (quality==best[j-low]))
        take = take[np.r_[True,np.diff(j[take])!=0]]
        i,j,d = i[take],j[take],direction[take]
        L,R = left[take],right[take]
        g = G+gravity[take]
        left_noise = (noise[i]+noise[i+1])/2
        right_noise = (noise[j]+noise[j+1])/2
        drift = (centre(e,i,j)-abs(gravity[take]))
        mass = .25*((x[i]+x[i+1]+x[i+2])-3*g)*d
        brake = .25*(3*g-(x[j-1]+x[j]+x[j+1]))*d
        feats = np.column_stack([
            L,R,np.minimum(L,R),np.maximum(L,R),symmetry[take],abs(L-R),
            abs(gravity[take]),quiet[take],inner[take],drift,left_noise,right_noise,
            np.maximum(left_noise,right_noise),peak_noise[take],
            np.mean([spread[i],spread[i+1],spread[j],spread[j+1]],axis=0),
            abs(x[i]-x[i+1]),abs(x[j]-x[j+1]),d*(x[i+2]-g),d*(g-x[j-1]),
            mass,brake,abs(mass-brake),
            .5*(mass+brake),quality[take],(j-i)/HZ,
            abs(med[i]-mean[i])+abs(med[j]-mean[j]),
            abs(med[i+1]-mean[i+1])+abs(med[j+1]-mean[j+1])])
        chunks.append((j+1,d,quality[take],feats))
    if not chunks:
        return empty()
    result = Hypotheses(*[np.concatenate(v) for v in zip(*chunks,strict=True)])
    require(result.features.shape==(len(result.index),DIMS) and np.isfinite(result.features).all()
            and np.all(np.diff(result.index)>0) and np.isin(result.sign,(-1,1)).all(),'Invalid pairs')
    return result


def samples(proposal,label):
    # AICOS labels apply to a complete activity. Only pick a local cluster of
    # likely positive pairs. For negatives, sample distinct spurious peaks.
    for d in (-1,1):
        ix = np.flatnonzero(proposal.sign==d)
        if not len(ix):
            continue
        order = ix[np.argsort(-proposal.score[ix],kind='stable')]
        positive = int(label==d)
        if positive:
            ref = proposal.index[order[0]]
            used = order[abs(proposal.index[order]-ref)<=HZ][:5]
        else:
            used = []
            for j in order:
                if all(abs(proposal.index[k]-proposal.index[j])>=HZ for k in used):
                    used.append(j)
                if len(used)==4:
                    break
        for j in used:
            yield proposal.features[j], positive, 1./len(used)


def fit(records,truth):
    data=[]
    covered=0
    for x,y in zip(records,truth,strict=True):
        bag = list(samples(pairs(x),y))
        covered += int(any(v[1] for v in bag))
        data.extend(bag)
    features,labels,weight = [np.asarray(a) for a in zip(*data,strict=True)]
    for val in (0,1):
        mask=labels==val
        require(np.any(mask),'Training class missing')
        weight[mask] /= np.sum(weight[mask])
    model=RandomForestClassifier(n_estimators=160,min_samples_leaf=2,max_features='sqrt',
        bootstrap=True,random_state=260125,n_jobs=1)
    model.fit(features,labels,sample_weight=weight*len(labels)/2)
    stamp=sha256()
    for tree in model.estimators_:
        for k in ('feature','children_left','children_right','threshold','value'):
            stamp.update(getattr(tree.tree_,k).tobytes())
    return model,dict(features=DIMS,trees=len(model.estimators_),rows=len(labels),
                      positives=int(labels.sum()),events_covered=covered,weights=stamp.hexdigest())


def decide(proposal,scores):
    indices = proposal.index
    strong = scores>=THRESHOLD
    sign = proposal.sign
    agree = (np.diff(indices)==1)&(np.diff(sign)==0)&strong[:-1]&strong[1:]
    pos = np.flatnonzero(agree)+1
    return np.c_[indices[pos],sign[pos]]


def offline(proposal,scores):
    if not len(scores) or scores.max()<.5:
        return 0
    return int(proposal.sign[scores.argmax()])


def predict(model,proposals):
    sizes=np.array([len(r.index) for r in proposals],int)
    if not np.sum(sizes):
        return [np.empty(0) for _ in proposals]
    x=np.concatenate([r.features for r in proposals])
    prob=model.predict_proba(x)[:,1]
    return np.split(prob,np.cumsum(sizes)[:-1])
