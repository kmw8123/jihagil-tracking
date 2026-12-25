"""Recover actual signed height only for time windows that passed pressure checks."""
from zipfile import ZipFile
from hashlib import sha256
import json
import numpy as np
from lift_inertial import signals, review, run as activity
from lift_inertial.signals import prep, require, prior
from lift_causal import compare, package, clock, run
from carry_pressure.export import encode


def extract():
    verify=review.read(compare.REPORT)
    compare.verify(verify)
    q,t,digest=clock.clocks()
    x,source=signals.cache('validation')
    require(digest==review.read(run.FROZEN)['clock'] and source==clock.HISTORY['seal']['validation'],
            'Stale inputs')
    rows={k:[] for k in run.SCENARIOS}
    with compare.child(review.read(package.META)) as predict:
        for a,b,c in zip(q,t,x,strict=True):
            observed=predict(bin=encode(np.c_[b,c]),clock=encode(a))['results']
            for k in run.SCENARIOS:
                rows[k].append(observed[k])
    require(run.signature(rows)==verify['summaries']['digest'],'Changed JS decisions')
    print('Verified JS clock',len(q),flush=True)
    return q,rows['observed']


def heights(z,key,q):
    result={}
    indices=np.where(q[:,2]!=0)[0]
    if not len(indices):
        return result
    base=key.rsplit('/',1)[0]
    def first(name):
        path=base+'/'+name+'.txt'
        if path not in z.NameToInfo:
            return np.inf
        with z.open(path) as f:
            line=f.readline(256).strip()
        return float(line.split(b',',1)[0])*1e-9 if line else np.inf
    origin=min(first(k) for k in ('Accelerometer','Gyroscope','Barometer'))
    require(abs(np.ceil(2*origin)/2-origin-q[0,0])<1.e-7,'Unmatched sensor phase')
    p=prep.read_sensor(z,base+'/Barometer.txt',2)
    empty=np.empty((0,4))
    for i in indices:
        now=round((origin+q[i,0])*2)/2
        lo,hi=np.searchsorted(p[:,0],[now-12,now],side='right')
        b=p[lo:hi]
        x=prep.features(empty,empty,b)
        require(x[24]==1 and x[25]*q[i,2]>=1.5 and x[35]*q[i,2]>=.7 and now-b[-1,0]<=1,
                'Original height check failed')
        result[int(i)]=float(x[25])
    return result


def packets():
    q,events=extract()
    keys=signals.order('validation')
    require(prep.sha(prep.ARCHIVE)==prep.OFFICIAL,'Original archive')
    stream=[]
    with ZipFile(prep.ARCHIVE) as z:
        for clockrow,row,key in zip(q,events,signals.selected(z,keys),strict=True):
            height=heights(z,key,clockrow)
            timeline=[]
            for s,d in row['wait']:
                i=int(np.searchsorted(clockrow[:,0],s))
                require(i<len(clockrow) and clockrow[i,0]-s<=.5000001,'Invalid delivery time')
                p=height.get(i) if clockrow[i,0]==s else None
                if p is not None:
                    require(p*d>=1.5,'Incorrect pressure sign')
                timeline.append([i,int(d),p])
            require(len(height)==sum(h is not None for _,_,h in timeline),'Missing pressure approvals')
            stream.append(dict(ticks=len(clockrow),events=timeline))
    # Only now assign synthetic landing directions from actual activity classes.
    digest=sha256(json.dumps(stream,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    x,y,who,acts=prior.rows('validation',prior.assignment())
    target=activity.directions(y)
    require(len(stream)==943 and len(set(who))==21,'Scope')
    for k,filter_pressure in [('wait',False),('pressure',True)]:
        predicted=np.array([[any(d==v and (not filter_pressure or h is not None)
                             for _,d,h in row['events']) for v in (1,-1)] for row in stream],bool)
        totals=activity.score(target,who,acts,predicted)['totals']
        require(totals==review.read(run.REPORT)['results']['observed']['all']['policies'][k]['totals'],
                'Incompatible activity counts')
    return dict(digest=digest,activities=[dict(**v,direction=int(d)) for v,d in zip(stream,target,strict=True)])


if __name__=='__main__':
    p=packets()
    print(len(p['activities']),p['digest'])
