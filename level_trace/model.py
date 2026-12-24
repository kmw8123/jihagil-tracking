"""Train only with the local venue survey. No validation labels, positions or destinations."""
from collections import Counter
import numpy as np
from scipy.ndimage import maximum_filter1d
from sklearn.ensemble import ExtraTreesClassifier

from altitude_transfer.pressure import switches,require
from signal_sequence.history import channels

POWERS = (1,2,4)
FIELDS = ('t','age','db','kind','time','source')


def extract(obs,keys):
    """One update per received half-second batch. Four causal bins describe each scan."""
    require(set(obs)==set(FIELDS) and len(keys)>0 and len(set(keys))==len(keys),'Feature scope')
    t = obs['t']
    require(len(t)>0 and np.allclose(np.diff(t),.5,atol=1.e-7,rtol=0)
            and not np.any(obs['kind']!=0),'Only half-second Wi-Fi streams')
    age = obs['age']
    keep = ((age>=0)&(age<=5)&(obs['time']>t[0]-.5)&(obs['time']<=t[-1])
            &(obs['db']>-100)&np.isin(obs['source'],keys))
    rows = np.searchsorted(t,obs['time'][keep])
    order = keys.argsort()
    slots = order[np.searchsorted(keys[order],obs['source'][keep])]
    a = np.zeros((len(t),len(keys)),dtype='f4')
    np.maximum.at(a,(rows,slots),(100.+obs['db'][keep])*np.exp(-age[keep]/12.))
    live = np.flatnonzero((a>0).sum(1)>=3)
    # For size 4 and origin 1, SciPy uses offsets -3,-2,-1,0.
    x = maximum_filter1d(a,4,axis=0,origin=1,mode='constant')[live]
    relative = x/np.maximum(1.,x.max(axis=1,keepdims=True))
    return live,np.c_[x,relative,x>0].astype('f4')


def topology(rows):
    """Symmetric support is restricted to observed pairs. Each row is a distribution."""
    levels = np.unique(np.concatenate([r['mark'][:,3] for r in rows]))
    edges = np.zeros((len(levels),len(levels)))
    dwell = np.zeros(len(levels))
    for r in rows:
        f = r['f'][np.isfinite(r['f'])]
        np.add.at(dwell,np.searchsorted(levels,f),1)
        j = np.searchsorted(levels,r['mark'][:,3])
        a,b = j[:-1],j[1:]
        move = a!=b
        np.add.at(edges,(a[move],b[move]),.5)
        np.add.at(edges,(b[move],a[move]),.5)
    stay = np.maximum(1.,dwell)
    matrix = edges+np.diag(stay)
    return levels,matrix/matrix.sum(1)[:,None]


def train(rows):
    levels,matrix = topology(rows)
    keys,ble = channels(rows)
    require(not len(ble) and all(not np.any(w['kind']) for w in rows),'Unexpected modality')
    if len(levels)==1:
        return dict(levels=levels,matrix=matrix,keys=keys,n=0)
    x,y = [],[]
    for w in rows:
        ticks,a = extract({k:w[k] for k in FIELDS},keys)
        f = w['f'][ticks]
        ok = np.isfinite(f)
        x.append(a[ok])
        y.append(f[ok])
    target = np.concatenate(y)
    require(len(target)>0,'No training measurements')
    clf = ExtraTreesClassifier(n_estimators=160,min_samples_leaf=2,max_features='sqrt',
                              n_jobs=1,class_weight='balanced',random_state=71420)
    clf.fit(np.vstack(x),target)
    return dict(levels=levels,matrix=matrix,keys=keys,n=len(target),classifier=clf)


def scans(obs,net):
    ticks,x = extract(obs,net['keys'])
    votes = np.zeros((len(ticks),len(net['levels'])))
    if len(x):
        clf = net['classifier']
        votes[:,np.searchsorted(net['levels'],clf.classes_)] = clf.predict_proba(x)
    return ticks,votes


def track(net,events,start,n,power,carry=False):
    """One filtering pass. NaN delegates to the existing display outside a 6 s hold."""
    levels,matrix = net['levels'],net['matrix']
    ticks,probs = events
    require(start in levels and power in (None,*POWERS) and n>0 and probs.shape==(len(ticks),len(levels))
            and np.all(np.diff(ticks)>0) and np.all((ticks>=0)&(ticks<n))
            and (probs>=0).all() and np.allclose(probs.sum(1),1.),'Invalid scans')
    state = (levels==start).astype(float)
    estimate = start if carry else np.nan
    out = np.full(n,np.nan)
    j,last = 0,-100
    for i in range(n):
        state = state@matrix
        if j<len(ticks) and ticks[j]==i:
            if power is None:
                state = probs[j]
            else:
                state *= (probs[j]+.01)**power
                state /= state.sum()
            k = int(state.argmax())
            if state[k]>=.6:
                estimate,last = levels[k],i
            j += 1
        if carry or i-last<=12:
            out[i] = estimate
    return out


def choose(scores):
    def score(x):
        r = scores[str(x)]
        return ((r['change_hit']/r['change']+r['same_hit']/r['same'])/2
                - r['returns10']/(r['change']+r['same']))
    return max(POWERS,key=score)


def fit(groups):
    models,summary = {},{}
    cv = {str(k):Counter() for k in POWERS}
    for name,rows in groups.items():
        net = train(rows)
        models[name] = net
        summary[name] = dict(records=len(rows),levels=len(net['levels']),slots=len(net['keys']),
                             training_scans=net['n'],links=int(((net['matrix']>0).sum()-len(net['levels']))//2))
        if len(net['levels'])==1:
            continue
        for i,w in enumerate(rows):
            small = train(rows[:i]+rows[i+1:])
            require(np.array_equal(small['levels'],net['levels']),'Incomplete survey fold')
            votes = scans({k:w[k] for k in FIELDS},small)
            y = w['mark']
            ix = w['t'].searchsorted(y[1:,0],side='right')-1
            require(ix.min()>=0 and np.all(y[1:,0]-w['t'][ix]<=.501),'Clock mismatch')
            change = np.diff(y[:,3])!=0
            for power in POWERS:
                view = track(small,votes,y[0,3],len(w['t']),power,True)
                hit = view[ix]==y[1:,3]
                cv[str(power)].update(walks=1,change=int(change.sum()),same=int((~change).sum()),
                                      change_hit=int((change&hit).sum()),same_hit=int((~change&hit).sum()))
                cv[str(power)].update(switches(view))
    return models,dict(buildings=summary,cv=cv,power=choose(cv))


def overlay(base,t,proposed,pressure):
    require(len(base)==len(proposed)==len(t) and base.shape==(len(t),3),'Length mismatch')
    out = base.copy()
    used = np.isfinite(base).all(1)&np.isfinite(proposed)
    if len(pressure):
        used &= t<pressure[0,0]
    out[used,2] = proposed[used]
    return out,int(used.sum())
