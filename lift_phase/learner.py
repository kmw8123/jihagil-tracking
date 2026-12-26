"""The inference path receives only finalized magnitude bins and their delivery clock."""
from hashlib import sha256
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from lift_inertial.signals import require
from .samples import milestones

SCALES=(4,12)
CHOICES=tuple((a,b,k) for a in (.35,.5) for b in (.35,.5,.65) for k in (1,2))

def features(x,seconds):
    """End a trailing window on each complete half second. Ignore incomplete windows."""
    require(seconds in SCALES and x.shape[1]==4,'Magnitude only')
    width=4*seconds
    out=np.full((len(x)//2,78),np.nan,dtype=np.float32)
    if len(x)<width:
        return out
    view=np.lib.stride_tricks.sliding_window_view(x,width,axis=0)[::2]
    valid=np.isfinite(view).all(axis=(1,2))
    if not valid.any():
        return out
    w=view[valid]
    a=.65*w[:,0,:]+.35*w[:,2,:]
    c=a-a.mean(axis=1,keepdims=True)
    u=w[:,3,:]
    drift=w[:,0,:]-w[:,2,:]
    v=np.cumsum(c,axis=1)*.25
    def half(values):
        return values.reshape(len(values),8,-1).mean(axis=2)
    result=[half(c),half(abs(c)),half(u),half(w[:,1,:]),half(v),half(drift)]
    for size in (4,8,width):
        f=c[:,-size:]
        h=u[:,-size:]
        result.append(np.column_stack([f.mean(1),f.std(1),f.max(1),f.min(1),
            np.mean(abs(np.diff(f,axis=1)),axis=1),h.mean(1),h.max(1),
            np.mean(f[:,:size//2],axis=1)-np.mean(f[:,size//2:],axis=1)]))
    result.append(np.column_stack([np.argmax(c,axis=1)/width,np.argmin(c,axis=1)/width,
                                   v.min(1),v.max(1),v.sum(1)*.25,np.std(v,axis=1)]))
    values=np.concatenate(result,axis=1)
    require(values.shape[1]==out.shape[1] and np.isfinite(values).all(),'Invalid feature')
    out[np.flatnonzero(valid)+width//2-1]=values
    return out

def phases(t,h,dy,direction):
    # This function is used for weak supervision only. Never call it at inference.
    y=np.zeros(len(t),int)
    if not direction:
        return y
    onset,arrival=milestones(t,h,dy)
    if not np.isfinite(arrival):
        return np.full(len(t),-1)
    y[(t>=onset)&(t<arrival)]=1 if direction>0 else 2
    y[(t>=arrival)&(t<=arrival+2.)]=3 if direction>0 else 4
    y[t>arrival+2.]=-1
    return y

def sample(choices,timelines,dy,truth,who,rows):
    features_used=[]
    target=[]
    groups=[]
    for i in rows:
        clock=timelines[i]
        y=phases(clock[:,0],clock[:,1],dy[i],truth[i])
        use=np.isfinite(choices[i]).all(axis=1)
        for c in range(5):
            keep=np.flatnonzero(use&(y==c))
            if not len(keep):
                continue
            if c==0 and len(keep)>20:
                keep=keep[np.linspace(0,len(keep)-1,20,dtype=int)]
            target.append(y[keep])
            features_used.append(choices[i][keep])
            groups.append(np.repeat(who[i],len(keep)))
    x,y,group=np.vstack(features_used),np.concatenate(target),np.concatenate(groups)
    weight=np.zeros(len(y))
    for c in range(5):
        mask=y==c
        unique,inv,counts=np.unique(group[mask],return_inverse=True,return_counts=True)
        require(len(unique)>0,'Empty phase')
        weight[mask]=1./counts[inv]/len(unique)
    np.testing.assert_allclose(np.bincount(y,weights=weight),np.ones(5))
    return x,y,weight*len(y)/5.

def fit(x,y,w):
    model=ExtraTreesClassifier(n_estimators=128,max_depth=12,min_samples_leaf=4,
               max_features=.6,random_state=261226,n_jobs=2)
    model.fit(x,y,sample_weight=w)
    signature=sha256()
    for t in model.estimators_:
        for col in ('children_left','children_right','feature','threshold','value'):
            signature.update(getattr(t.tree_,col).tobytes())
    return model,dict(examples=np.bincount(y).tolist(),weights=signature.hexdigest())

def score(model,windows):
    x=np.vstack(windows)
    valid=np.isfinite(x).all(axis=1)
    out=np.zeros((len(x),5))
    if valid.any():
        out[valid]=np.round(model.predict_proba(x[valid]),12)
    return np.split(out,np.cumsum(list(map(len,windows)))[:-1])

def blend(short,long):
    both=(short.sum(1)>0)&(long.sum(1)>0)
    return (short+long)/(1.+both[:,None])

def decide(t,probs,choice):
    """First decision only. Neither arrival labels nor the end of activity are inputs."""
    move,stop,streak=choice
    n=len(t)
    require(probs.shape==(n,5),'Count')
    first=None
    for d in (1,-1):
        a,b=(1,3) if d==1 else (2,4)
        starts=np.flatnonzero((probs[:,a]>=move)&(probs[:,a]>probs[:,3-a]))
        candidate=(probs[:,b]>=stop)&(probs[:,b]>probs[:,7-b])
        if streak==2:
            candidate[1:]&=candidate[:-1]&(np.diff(t)>.0)&(np.diff(t)<=.75)
            if n:candidate[0]=False
        ends=np.flatnonzero(candidate)
        if not len(starts) or not len(ends):
            continue
        i=np.searchsorted(t[starts],t[ends]-1.,side='right')-1
        valid=ends[(i>=0)&(t[ends]-t[starts[i]]<=20.)]
        if len(valid) and (first is None or valid[0]<first[0]):
            first=(int(valid[0]),d)
    return first
