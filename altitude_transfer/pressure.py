"""Only survey labels and pressure readings received by the current tick."""
from collections import deque, Counter
import warnings
import numpy as np
from tracking.motion import at,median_pressure

MODES = ('regular','early','careful')


def require(value,text):
    if not value:
        raise ValueError(text)


def survey(rows):
    levels = np.unique(np.concatenate([y[:,3] for y,_ in rows]))
    require(np.all(np.diff(levels)==1),'Non-adjacent floors')
    if len(levels)<2:
        return levels,np.zeros(1),0
    heights = []
    for y,p in rows:
        if not len(p) or not np.array_equal(np.unique(y[:,3]),levels):
            continue
        pressure = median_pressure(p,y[:,0])
        med = np.array([np.nanmedian(pressure[y[:,3]==level]) for level in levels])
        gap = -8434.5*np.diff(np.log(med))
        if np.all((gap>1.8)&(gap<9.)):
            heights.append(gap)
    if not heights:
        return None
    n = len(heights)
    dz = (n*np.median(heights,axis=0)+np.median(heights))/(n+1)
    return levels,np.r_[0.,dz.cumsum()],n


def read_pressure(p,t,mode):
    if mode!='early':
        return median_pressure(p,t)
    values,ok = at(p,t[:,None]-.2*np.arange(4),1.2)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        return np.nanmedian(np.where(ok,values[...,0],np.nan),axis=1)


def correct(t,base,p,start,model,mode):
    levels,z,count = model
    require(mode in MODES and len(t)==len(base) and start in levels and
            np.allclose(np.diff(t),.5,atol=1.e-7,rtol=0),'Input clock or launch')
    result = base.copy()
    if not len(p) or len(levels)==1:
        return result
    require(count>0 and p.ndim==2 and p.shape[1]==2 and np.isfinite(p).all()
            and (p[:,1]>0).all() and (np.diff(p[:,0])>=0).all(),'Invalid pressure')
    clock = np.r_[t[0]-.5,t]
    values = read_pressure(p,clock,mode)
    if not np.isfinite(values[0]):
        return result
    idx = int(np.flatnonzero(levels==start)[0])
    raw = z[idx]-8434.5*np.log(values/values[0])
    stable = deque([raw[0]],maxlen=21)
    pending = None
    offset = 0.
    margin = dict(early=.08,regular=.17,careful=.30)[mode]
    for i in range(1,len(raw)):
        v = raw[i]
        if not np.isfinite(v):
            stable.clear()
            pending = None
            continue
        stable.append(v)
        before = raw[i-2] if i>=2 else np.nan
        if mode=='early' and np.isfinite(before):
            v += max(-.4,min(.4,.5*(v-before)))
        distance = np.abs(z-(v-offset))
        new = int(np.argmin(distance))
        if distance[idx]>distance[new]+2*margin:
            if mode!='careful' or pending==new:
                idx = new
                pending = None
            else:
                pending = new
        else:
            pending = None
        if len(stable)==21 and max(stable)-min(stable)<1.2:
            drift = sum(stable)/21-offset-z[idx]
            if abs(drift)<1.35:
                offset += max(-.0125,min(.0125,.035*drift))
        if np.isfinite(result[i-1]).all():
            result[i-1,2] = levels[idx]
    return result


def switches(f):
    changes = returns = 0
    last = deque(maxlen=20)
    for q in f:
        if not np.isfinite(q):
            last.clear()
            continue
        if last and last[-1]!=q:
            changes += 1
            returns += int(q in last)
        last.append(q)
    return Counter(switches=changes,returns10=returns)


def select(totals):
    def rank(k):
        row = totals[k]
        return ((row['change_hit']/row['change']+row['same_hit']/row['same'])/2,-row['returns10'])
    return max(MODES,key=rank)


def fit(train):
    totals = {k:Counter() for k in MODES}
    models,meta = {},{}
    for site,rows in train.items():
        model = survey(rows)
        require(model is not None,'Missing training survey')
        models[site] = model
        levels,z,n = model
        notes = Counter(train=len(rows),profiles=n,used=0,no_pressure=0,no_model=0,single=0)
        for i,(y,p) in enumerate(rows):
            if len(levels)==1:
                notes.update(single=1)
                continue
            if not len(p):
                notes.update(no_pressure=1)
                continue
            local = survey(rows[:i]+rows[i+1:])
            if local is None or not np.array_equal(local[0],levels):
                notes.update(no_model=1)
                continue
            notes.update(used=1)
            start = y[0,3]
            t = y[0,0]+.5*np.arange(1,1+int(2*(y[-1,0]-y[0,0])))
            ix = np.searchsorted(t,y[1:,0],side='right')-1
            require(ix.min()>=0,'Bad training clock')
            changed = np.diff(y[:,3])!=0
            base = np.zeros((len(t),3))
            base[:,2] = start
            for mode,row in totals.items():
                f = correct(t,base,p,start,local,mode)[:,2]
                hit = f[ix]==y[1:,3]
                row.update(change=int(changed.sum()),same=int((~changed).sum()),
                           change_hit=int((changed&hit).sum()),same_hit=int((~changed&hit).sum()))
                row.update(switches(f))
        meta[site] = dict(notes,gaps_m=np.diff(z).round(3).tolist())
    return models,dict(sites=meta,folds=totals,choice=select(totals))
