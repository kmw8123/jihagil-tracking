"""Acceleration-only prediction features and a separate barometric comparison channel."""
from zipfile import ZipFile
from pathlib import Path
from hashlib import sha256
import numpy as np
from lift_inertial import model,signals,run,review,cross
from lift_inertial.signals import prior,require,prep
from lift_causal.fusion import replay
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent

def first(p,s,received,end):
    """Use existing causal decisions. A pair is identified by the later acceleration tick."""
    choice=model.decide(p,s)
    if not len(choice):
        return None
    accepted=np.searchsorted(p.index,choice[:,0])
    events=[(float(received[p.index[k]]),int(p.index[k]),int(p.sign[k]),float(s[k])) for k in accepted]
    alarms=replay([],events,end,'missing')['wait']
    if not alarms:
        return None
    at,sign=alarms[0]
    window=[k for k in accepted if at-2-1.e-8<=received[p.index[k]]<=at]
    top=max(window,key=lambda k:s[k])
    # A new window can have a trailing score exactly 2s from a different window.
    if int(p.sign[top])!=sign:
        raise ValueError('Ambiguous window')
    j=int(p.index[top])
    until=max(at,float(received[j])+1.)
    if end<until:
        return None
    visible=np.searchsorted(received,until,side='right')
    return int(sign),j,int(visible),p.features[top].copy()

def channels(x,first_pick):
    d,j,n,features=first_pick
    assert j<n<=len(x)
    a=x[:n]
    i=j-round(4*features[24])-1
    require(i>=0 and j-i>=9,'Pulse pair')
    v=[]
    # Magnitude, no attitude or station information.
    mid=.65*a[:,0]+.35*a[:,2]
    for side in [0,2,4]:
        t=mid[max(0,i-side):j+1+side]
        if not np.isfinite(t).all():
            return None
        centered=t-np.mean(t)
        speed=np.cumsum(centered)*.25
        distance=speed.sum()*.25
        v.extend([d*distance,d*np.mean(speed),np.max(d*speed),np.min(d*speed),
                  np.mean(t)-model.G,np.std(t),np.mean(abs(centered))])
    return np.r_[features,v]

def reference(a,p,d):
    if not d:
        return 'other',np.nan
    if not len(p):
        return 'absent',np.nan
    if not np.isfinite(p).all() or not (p[:,1]>0).all():
        return 'invalid',np.nan
    values=[]
    for at,subset in [(a[0,0],p[p[:,0]<=p[0,0]+1]),(a[-1,0],p[p[:,0]>=p[-1,0]-1])]:
        if len(subset)<3 or subset[-1,0]-subset[0,0]<.5:
            return 'short',np.nan
        if abs(np.median(subset[:,0])-at)>1.5:
            return 'unaligned',np.nan
        pressure=subset[:,1]
        if 8434.5*np.log(pressure.max()/pressure.min())>.8:
            return 'unstable',np.nan
        values.append(np.median(pressure))
    y=-8434.5*np.log(values[1]/values[0])
    if not 1.5<=y*d<=60:
        return 'incompatible',np.nan
    return 'eligible',float(y)

def masks(part):
    _,y,who,_=prior.rows(part,prior.assignment())
    labels=run.directions(y)
    x,digest=signals.cache(part)
    return x,labels,who,digest

def build(part):
    require(part in ('train','validation'),'Scope')
    data,labels,who,digest=masks(part)
    keys=signals.order(part)
    if part=='train':
        fold=cross.groups(who,labels)
        expected=review.read(cross.PATH)['folds']
    else:
        fold=np.zeros(len(data),int)
        train,truth,people,_=masks('train')
        require(not set(who)&set(people),'Participant overlap')
    result=[None]*len(data)
    trees=[]
    with ZipFile(prep.ARCHIVE) as z:
        paths=signals.selected(z,keys)
        for k in np.unique(fold):
            dev=np.flatnonzero(fold==k)
            if part=='train':
                fit=np.flatnonzero(fold!=k)
                learner,info=model.fit((data[i] for i in fit),labels[fit])
                require(info['weights']==expected[k]['weights'],'OOF detector')
            else:
                learner,info=model.fit(train,truth)
                require(info==review.read(run.TRAIN)['model'],'Frozen detector')
            trees.append(info['weights'])
            for base in range(0,len(dev),32):
                batch=dev[base:base+32]
                hypotheses=[model.pairs(data[i]) for i in batch]
                for ix,h,s in zip(batch,hypotheses,model.predict(learner,hypotheses),strict=True):
                    path=paths[ix]
                    pick=None
                    d=int(labels[ix])
                    if d or len(model.decide(h,s)):
                        a=prep.read_sensor(z,path,4)
                        ticks=np.floor((a[:,0]-a[0,0])*4).astype(int)
                        received=a[np.searchsorted(ticks,np.arange(1,int(ticks[-1])+1)),0]-a[0,0]
                        require(len(received)==len(data[ix]),'Time mismatch')
                        pick=first(h,s,received,a[-1,0]-a[0,0])
                    vector=channels(data[ix],pick) if pick else None
                    if pick:
                        # Removing every future bin must preserve the actual prediction features.
                        prefix=model.pairs(data[ix][:pick[2]])
                        xp=prefix.features[np.searchsorted(prefix.index,pick[1])]
                        np.testing.assert_allclose(xp,pick[3],atol=1.e-10,rtol=0)
                        if vector is not None:
                            np.testing.assert_array_equal(vector,channels(data[ix][:pick[2]],pick))
                    ref='other',np.nan
                    if d:
                        p=prep.read_sensor(z,path.rsplit('/',1)[0]+'/Barometer.txt',2)
                        ref=reference(a,p,d)
                    result[ix]=(ref[0],ref[1],pick[0] if pick else 0,
                                vector if vector is not None else np.full(48,np.nan))
            print(part,'fold',int(k)+1,'checked',len(dev),flush=True)
    reason,y,sign,x=map(np.asarray,zip(*result))
    require(x.shape==(len(keys),48),'Features')
    return dict(reason=reason,y=y,sign=sign,x=x,fold=fold,models=np.array(trees),bins=np.array(digest))

def stamp():
    return sha256((review.stamp(HERE/'segments.py')+review.stamp(HERE/'PLAN.md')+
                   review.stamp(cross.PATH)+review.stamp(run.TRAIN)+prep.OFFICIAL).encode()).hexdigest()

def load(part):
    require(part in ('train','validation'),'Split')
    token=stamp()
    cache=prep.CACHE.resolve()
    require(cache!=HERE.parent and HERE.parent not in cache.parents,'Private cache')
    p=cache/f'lift-distance-{token[:16]}-{part}.npz'
    if not p.exists():
        require(prep.sha(prep.ARCHIVE)==prep.OFFICIAL,'Archive')
        with threadpool_limits(limits=1):
            doc=build(part)
        with p.open('xb') as out:
            np.savez_compressed(out,token=np.array(token),**doc)
    with np.load(p,allow_pickle=False) as z:
        d=dict(z)
    require(str(d.pop('token'))==token,'Stale split')
    _,truth,who,bins=masks(part)
    require(str(d['bins'])==bins and d['x'].shape==(len(who),48),'Cache')
    return d,truth,who

if __name__=='__main__':
    import sys
    from collections import Counter
    d,y,g=load(sys.argv[1])
    print(Counter(d['reason'].tolist()))
