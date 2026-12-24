"""Out-of-walk similarities to measured arrivals, plus source-time sensor evidence."""
import numpy as np
from altitude_transfer import pressure
from altitude_transfer.pressure import require
from level_online import model as online
from level_trace import model as trace
from signal_sequence import history

FIELDS = (*trace.FIELDS,'mag','valid')
RAW = ('ACCE','PRES','GYRO')
LAGS = np.array([0,2,4,8,12,16,20])


def restrict(w,raw,n):
    t = w['t'][:n]
    require(0<len(t)==n and set(raw)==set(RAW),'Sensor channels')
    mask = w['time']<=t[-1]
    a = {k:(w[k][:n] if k in ('t','mag','valid') else w[k][mask]) for k in FIELDS}
    return a,{k:v[v[:,0]<=t[-1]] for k,v in raw.items()}


def patterns(w,keys,ix):
    require(set(w)==set(FIELDS) and ix.min()>=0 and ix.max()<len(w['t']),'Sensor window')
    wifi,_ = history.streams(w,'full',(keys,np.array([],int)))
    j = ix[:,None]-LAGS
    index = j.clip(0)
    radio = history.unit((np.maximum(wifi[index]-5.,0.))**1.4)
    use = w['valid'][index] & (j>=0)
    field = w['mag'][index]
    delta = field-field[:,0:1]
    angle = 2.*np.tanh((field-[45.,-10.,30.])/[22.,32.,20.])
    magnetic = np.concatenate((np.sin(angle),np.cos(angle),np.tanh(delta/9.)),axis=2)
    scale = np.sqrt(np.array([.32,.21,.16,.12,.09,.06,.04]))[None,:,None]
    def pack(x,present):
        a = (scale*x*present[:,:,None]).reshape(len(ix),-1)
        return history.unit(a).astype('f4')
    return pack(radio,j>=0),pack(magnetic,use)


def atlas(rows,raw):
    require(len(rows)==len(raw)>0,'Training correspondence')
    net = trace.train(rows)
    levels = net['levels']
    profile = pressure.survey([(w['mark'],r['PRES']) for w,r in zip(rows,raw,strict=True)])
    require(profile is not None and np.array_equal(levels,profile[0]),'Training floor heights')
    refs = []
    links = []
    for w in rows:
        y = w['mark']
        ix = w['t'].searchsorted(y[1:,0],side='right')-1
        require(ix.min()>=0 and np.all(y[1:,0]-w['t'][ix]<=.501),'Training clocks')
        x = {k:w[k] for k in FIELDS}
        changed = np.diff(y[:,3])!=0
        refs.append((*patterns(x,net['keys'],ix),y[1:,3],changed))
        for i in np.flatnonzero(changed):
            a,b = y[i:i+2,3]
            c,d = w['z'][i:i+2]
            links.extend(((a,b,c,d),(b,a,d,c)))
    signals = tuple(np.concatenate(v,0) for v in zip(*refs,strict=True))
    return dict(net=net,profile=profile,links=links,signals=signals)


def evidence(w,book):
    r,m = patterns(w,book['net']['keys'],np.arange(len(w['t'])))
    wr,wm,f,changed = book['signals']
    levels = book['net']['levels']
    cols = []
    for first in range(0,len(r),256):
        s = slice(first,first+256)
        wifi = np.round(r[s]@wr.T,5)
        magnetic = np.round(m[s]@wm.T,5)
        both = .64*wifi+.36*magnetic
        vote = np.exp(40.*(both-both.max(1,keepdims=True)))
        total = vote.sum(1)
        out = []
        for level in levels:
            same = f==level
            end = same&changed
            chosen = both[:,same]
            best = chosen.max(1)
            top = np.partition(chosen,-min(4,chosen.shape[1]),axis=1)[:,-4:].mean(1)
            mass = vote[:,same].sum(1)/total
            arrival = both[:,end].max(1) if end.any() else np.zeros(len(best))
            out.append(np.stack((best,top,mass,arrival,wifi[:,same].max(1),magnetic[:,same].max(1)),1))
        cols.append(np.stack(out,1))
    scores = np.vstack(cols)
    margin = scores-scores.max(1,keepdims=True)
    return np.concatenate([scores,margin,scores-online.lag(scores,6)],axis=2)


def features(w,raw,start,book):
    require(set(w)==set(FIELDS) and set(raw)==set(RAW),'Unlabeled channels only')
    obs = {k:w[k] for k in trace.FIELDS}
    x,live = online.features(obs,raw,start,book['net'],book['profile'])
    core = x['online']
    # Indices in the frozen level_online.features layout.
    # Wi-Fi recent score, pressure present, absolute altitude error, last 3s slope.
    require(core.shape[2]==76,'Upstream version')
    delta = core[:,:,17]
    change = core[:,:,25]
    scans = core[:,:,0]
    past = np.cumsum(scans,axis=0)
    recent = []
    for k in (4,12,24):
        prev = np.vstack((np.zeros_like(past[:k]),past[:-k])) if len(past)>=k else np.zeros_like(past)
        mean = (past-prev)/np.minimum(np.arange(1,len(past)+1),k)[:,None]
        recent.extend((mean,scans-mean,mean-mean.max(1,keepdims=True)))
    height = np.diff(book['profile'][1])
    span = np.minimum(np.r_[height[0],height],np.r_[height,height[-1]])
    corrected = delta+np.clip(.5*change,-.85,.85)
    temporal = np.stack((*recent,abs(delta/span),abs(corrected/span),abs(corrected)),2)
    all_features = np.concatenate((core,temporal,evidence(w,book)),axis=2).astype('f4')
    require(np.isfinite(all_features).all(),'Feature values')
    return all_features,live
