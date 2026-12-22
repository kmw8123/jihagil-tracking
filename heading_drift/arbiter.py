"""Predict the quality gap between two pairs of horizontal coordinates."""
from scipy.signal import lfilter
from scipy.spatial import cKDTree
import numpy as np
from .model import variants
from .run import HERE,locate,xy_options

def filt(x,seconds):
    k=1.-np.exp(-.5/seconds)
    return lfilter([k],[1.,k-1],x)/lfilter([k],[1.,k-1],np.ones(len(x)))

def feats(a,b,d,e,g):
    # No absolute angle, absolute coordinate, label, future sensor or record ID.
    valid=np.isfinite(a).all(1)&np.isfinite(b).all(1)
    def delta(x):
        return np.diff(x,prepend=x[:1])
    first=(a[:,0]+1j*a[:,1])
    second=(b[:,0]+1j*b[:,1])
    vec=second-first
    rel=e['gyro']*d['gyro'].conj()*e['az']*d['az'].conj()
    rel=rel/np.maximum(1.e-6,abs(rel))
    data=[abs(vec),abs(d['az']),abs(e['az']),abs(np.angle(rel)),abs(d['turn']),d['old']]
    for w in (4,20,60):
        sm=filt(rel,w)
        data.extend([abs(sm),abs(np.angle(sm)),filt(abs(d['turn']),w)])
    results=[]
    for p,state in ((first,d),(second,e)):
        raw=p.copy()
        p=np.where(valid,p,0.)
        v=delta(p)
        v[~valid|~np.r_[True,valid[:-1]]]=0.
        hd=state['gyro']*np.exp(1j*np.angle(state['az']))
        discrepancy=abs(v-.5*d['old']*hd)
        gap=np.full(len(p),25.)
        for lvl,h in zip(g['levels'],g.get('heights',g['height']*g['levels'])):
            pts=g['xyz'][abs(g['xyz'][:,2]-h)<=1.8,:2]
            sel=valid&(a[:,2]==lvl)
            if len(pts) and sel.any():
                gap[sel]=cKDTree(pts).query(np.c_[p[sel].real,p[sel].imag])[0].clip(0.,25.)
        x,y,r=d['gps'].T
        ok=valid&np.isfinite(r)&(r<=50.)
        gps=np.where(ok,abs(raw-x-1j*y)/np.maximum(5.,r),0.)
        f=[gap]
        for w in (4,20,60):
            f.extend([filt(gap,w),filt(abs(v),w),filt(abs(v).clip(0.,2.),w),
                      filt(discrepancy,w),abs(filt(hd,w)),abs(filt(v,w)),
                      filt(gps,w)/np.maximum(.02,filt(ok.astype(float),w))])
        results.append(np.column_stack(f))
    return np.nan_to_num(np.column_stack([*data,*results,results[1]-results[0]]),
                         nan=0.,posinf=0.,neginf=0.).astype('f')

def options(o,d,s,a,g,links):
    states,_=variants(o,d,a)
    paths=[locate(states[key],g,links,s[3],**xy_options())[0] for key in ('base','direct')]
    return *paths,feats(*paths,d,states['direct'],g)

def pack(forest):
    trees=[t.tree_ for t in forest.estimators_]
    off=np.cumsum([0]+[t.node_count for t in trees])[:-1]
    return dict(start=off,feature=np.concatenate([t.feature for t in trees]).astype('i2'),
                threshold=np.concatenate([t.threshold for t in trees]),
                left=np.concatenate([t.children_left+i for t,i in zip(trees,off)]).astype('i'),
                right=np.concatenate([t.children_right+i for t,i in zip(trees,off)]).astype('i'),
                score=np.concatenate([t.value.ravel() for t in trees]))

def infer(X,w):
    # Trees with maximum depth eight. A leaf never changes its own index.
    X=np.asarray(X,dtype='f')
    current=np.tile(w['start'],(len(X),1))
    for _ in range(8):
        f=w['feature'][current]
        right=X[np.arange(len(X))[:,None],f]>w['threshold'][current]
        current=np.where(f<0,current,np.where(right,w['right'][current],w['left'][current]))
    if np.any(w['feature'][current]>=0):raise ValueError('tree depth')
    return w['score'][current].mean(1)

def fuse(a,b,pred):
    if not (len(a)==len(b)==len(pred)):raise ValueError('length')
    if not np.array_equal(a[:,2],b[:,2],equal_nan=True):raise ValueError('inconsistent floors')
    score=filt(pred,4.)
    dist=np.linalg.norm(a[:,:2]-b[:,:2],axis=1)
    side=False
    weight=np.clip(.5+score*2.,0.,1.)
    for i,gap in enumerate(dist):
        if abs(score[i])>=.08:side=score[i]>0
        if gap>8.:weight[i]=float(side)
    result=a.copy()
    result[:,:2]+=weight[:,None]*(b[:,:2]-a[:,:2])
    return result
