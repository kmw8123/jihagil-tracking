"""Known-answer shifted interior copies. The detector receives sensor arrays only."""
import numpy as np
from . import digest,HERE,publish,require
from .audit import run,signature
from .search import CHANNELS,TOL


EXPECTED={
    'shifted_interior':'exact','tied_timestamps':'exact','noisy_interior':'approximate',
    'acceleration':'acceleration_only','rotation':'gyroscope_only','clock_conflict':'independent',
    'independent_motion':'clear','common_cadence':'clear','inactive':'clear',
    'short':'clear','interrupted':'clear','unaligned_clocks':'clear','sparse_activity':'clear',
}
SEEDS=tuple(range(12))


def fixture(kind,seed):
    """Random prefixes and a concealed offset with different ACCE and GYRO rates."""
    require(kind in EXPECTED,'Unknown synthetic challenge')
    rng=np.random.default_rng(seed)
    first=int(rng.integers(113,190))
    gap=int(rng.integers(18,98))*(1 if seed%2 else -1)
    if kind=='tied_timestamps':
        gap=2*(gap//2)
    second=first+gap
    span=300 if kind=='short' else int(rng.integers(560,620))
    shift=rng.uniform(70,370)*(-1 if seed%3 else 1)
    a,b={},{}
    for key,scale in zip(CHANNELS,(1,2),strict=True):
        n=1000*scale
        start=first*scale
        dest=second*scale
        length=span*scale
        t=np.arange(n)/(50*scale)
        if kind=='tied_timestamps':
            t=np.floor(np.arange(n)/2)/(25*scale)
        v=t+shift
        if kind=='clock_conflict' and key=='GYRO':
            v+=.038
        if kind=='interrupted':
            t[start+length//2:]+=.26
            v[dest+length//2:]+=.26
        if kind=='unaligned_clocks':
            v[::2]+=.006
        if kind=='noisy_interior':
            v+=rng.uniform(-.001,.001,n)

        motion=1. if key=='ACCE' else .1
        x,y=rng.standard_normal((2,n,3))*motion
        if kind=='inactive':
            x*=.003
        if kind=='common_cadence':
            pattern=np.sin(np.arange(n)*(2*np.pi*1.75/(50*scale)))[:,None]*motion
            x=pattern+.1*x
            y=pattern+.1*y
        if kind=='sparse_activity':
            x[start+scale*120:start+scale*470]=0.
        origin=slice(start,start+length)
        goal=slice(dest,dest+length)
        copy=(kind not in ('independent_motion','common_cadence')
              and not (kind=='rotation' and key=='ACCE')
              and not (kind=='acceleration' and key=='GYRO'))
        if copy:
            y[goal]=x[origin]
            if kind=='noisy_interior':
                y[goal]+=rng.uniform(-.93,.93,(length,3))*TOL[key]
        if key=='ACCE':
            x[:,2]+=9.81
            y[:,2]+=9.81
        a[key]=np.column_stack((t,x))
        b[key]=np.column_stack((v,y))
    return a,b


def classify(a,b):
    report=run({'train':[a.__getitem__],'validation':[b.__getitem__]})
    row=report['results']['train_validation']
    require(row['pairs']==1,'Bad pair count')
    return next((k for k in sorted(set(EXPECTED.values())-{'clear'}) if row[k]),'clear')


def hashes():
    return dict(signature(),**{'motion_overlap/challenge.py':digest(HERE/'challenge.py')})


def benchmark():
    counts={}
    for kind,want in EXPECTED.items():
        detections=[classify(*fixture(kind,seed)) for seed in SEEDS]
        counts[kind]=dict(expected=want,trials=len(detections),correct=detections.count(want))
    return dict(source=hashes(),cases=counts,trials=sum(v['trials'] for v in counts.values()),
                correct=sum(v['correct'] for v in counts.values()))


if __name__=='__main__':
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        doc=benchmark()
        print(doc['cases'])
        require(doc['correct']==doc['trials'],'Synthetic overlap regression')
        publish('synthetic',doc)
