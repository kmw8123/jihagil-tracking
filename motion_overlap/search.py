"""Sparse source anchors versus every possible target row, independent of clock origins."""
from collections import defaultdict
from hashlib import sha256
import numpy as np

from . import require

CHANNELS=('ACCE','GYRO')
STRIDE=32
LAGS=np.array([0,5,10,15])
CHUNK=32768
TOL={'ACCE':.02,'GYRO':.002}
SWING={'ACCE':.30,'GYRO':.03}
EPS=1.e-10
SPAN=3.
CLOCK=.002
EXACT_TIME=1.e-6


def checked(readers):
    """Ensure repeated reads cannot silently use a different waveform."""
    stamps={}
    def get(i,k):
        raw=readers[i](k)
        a=np.ascontiguousarray(raw,dtype='<f8')
        require(a.ndim==2 and a.shape[1]==4 and len(a)>0 and np.isfinite(a).all()
                and (np.diff(a[:,0])>=0.).all(),'Need nonempty, ordered, finite IMU arrays')
        current=sha256(a).digest()
        require(stamps.setdefault((i,k),current)==current,'Input changed between passes')
        return a
    return get


def anchored(raw,key,stride):
    """Require a local swing and a plausible timespan; no raw absolute time in signature."""
    step=CHUNK*stride
    stop=len(raw)-int(LAGS[-1])
    threshold=SWING[key]-(0 if stride==STRIDE else 2*TOL[key])
    for start in range(0,stop,step):
        j=np.arange(start,min(start+step,stop),stride)
        d=raw[j+LAGS[-1],0]-raw[j,0]
        j=j[(d>0)&(d<=.6+2*CLOCK)]
        if not len(j):
            continue
        x=raw[j[:,None]+LAGS,1:]
        ok=np.ptp(x,axis=1).max(axis=1)>=threshold-EPS
        if ok.any():
            yield j[ok],x[ok].reshape(-1,3*len(LAGS))


# Select eight features. Enumerate ALL grid cells touched by each source's tolerance
# box, then look up each target once. Hash collisions are rejected by raw 12-D checks.
COLUMNS=np.array([0,2,4,5,6,7,9,11])
MULTIPLIERS=np.array([31991,80699,314159,1018883,4301093,17001079,71101163,291020153],dtype=np.int64)


def index(values,key):
    width=12*TOL[key]
    selected=values[:,COLUMNS]
    lo=np.floor((selected-(TOL[key]+EPS))/width).astype('i8')
    hi=np.floor((selected+(TOL[key]+EPS))/width).astype('i8')
    require(np.all((hi>=lo)&(hi-lo<=1)),'Unsupported numeric input range')
    codes=lo@MULTIPLIERS
    refs=np.arange(len(values),dtype='i4')
    for at,mult in enumerate(MULTIPLIERS):
        keep=(lo[:,at]!=hi[:,at])[refs]
        codes=np.concatenate((codes,codes[keep]+mult))
        refs=np.concatenate((refs,refs[keep]))
    order=np.argsort(codes,kind='stable')
    return codes[order],refs[order]


def lookup(idx,x,key):
    codes,refs=idx
    targets=np.floor(x[:,COLUMNS]/(12*TOL[key])).astype('i8')@MULTIPLIERS
    starts=codes.searchsorted(targets)
    hit=np.flatnonzero((starts<len(codes)) & (codes[np.minimum(starts,len(codes)-1)]==targets))
    starts=starts[hit]
    counts=codes.searchsorted(targets[hit],side='right')-starts
    rows=np.repeat(hit,counts)
    loc=np.repeat(starts-np.cumsum(counts)+counts,counts)+np.arange(len(rows))
    return rows,refs[loc]


def candidates(get,count,key,progress=None):
    features=[]
    metadata=[]
    samples=0
    supported=0
    for i in range(count):
        a=get(i,key)
        samples+=len(a)
        before=len(features)
        for j,x in anchored(a,key,STRIDE):
            features.append(x)
            metadata.append(np.column_stack((np.full(len(j),i),j)).astype('i4'))
        supported+=int(len(features)!=before)
    log=dict(samples=samples,with_anchors=supported,anchors=sum(map(len,features)),searched=0,
             anchor_hits=0,lag_candidates=0,candidate_pairs=0)
    pairs=defaultdict(list)
    if not features:
        return pairs,log
    values=np.vstack(features)
    meta=np.vstack(metadata)
    del features,metadata
    grid=index(values,key)
    for target in range(1,count):
        a=get(target,key)
        intervals={}
        for j,x in anchored(a,key,1):
            log['searched']+=len(x)
            rows,idx=lookup(grid,x,key)
            ok=meta[idx,0]<target
            rows,idx=rows[ok],idx[ok]
            ok=np.max(abs(values[idx]-x[rows]),axis=1)<=TOL[key]+EPS
            rows,idx=j[rows[ok]],idx[ok]
            log['anchor_hits']+=len(idx)
            for row,(i,left) in zip(rows,meta[idx],strict=True):
                tag=(int(i),int(row-left))
                t=a[row,0]
                edge=intervals.setdefault(tag,[t,t])
                edge[1]=t
        for (left,lag),(t0,t1) in intervals.items():
            if t1-t0>=SPAN-EPS:
                pairs[left,target].append(lag)
                log['lag_candidates']+=1
        if progress and target%50==0:
            progress(key,target)
    log['candidate_pairs']=len(pairs)
    return pairs,log
