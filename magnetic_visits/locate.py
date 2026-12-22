"""Follow a magnetic landmark only while supported by a history of plausible motion."""
import numpy as np
from signal_match.features import magnetic
from signal_sequence.early import before
from cross_support.control import top
from visit_signal import predict,pool
from visit_signal.display import series


def signal(t,acc,mag):
    if acc.ndim!=2 or mag.ndim!=2 or acc.shape[1]!=4 or mag.shape[1]!=5:
        raise ValueError('Expected acceleration and a calibrated magnetic vector')
    for a in (acc,mag):
        if np.any(np.diff(a[:,0])<0) or not np.isfinite(a).all():
            raise ValueError('Sensor order or values')
    x,ok=magnetic(t,acc,mag)
    return dict(t=t,mag=x[:,:3].astype('f4'),valid=ok)


def clean(w):
    # No receiver events, keys or identifiers can enter the magnetic encoder.
    return {k:w[k] for k in ('t','mag','valid')}|dict(
        time=np.empty(0),age=np.empty(0),kind=np.empty(0,int),db=np.empty(0),source=np.empty(0,int))


def survey(rows):
    refs=[clean(w)|{k:w[k] for k in ('v','f','z','mark')} for w in rows]
    if not refs or any('v' not in w for w in refs):
        raise ValueError('Missing reference visits')
    keys,banks=pool.survey(refs,range(len(refs)))
    if any(len(k) for k in keys):
        raise ValueError('Unexpected packet')
    return keys,banks


def positions(w,v,f,atlas,models):
    keys,banks=atlas
    if any(len(k) for k in keys):
        raise ValueError('Radio not permitted')
    r=predict.run(clean(w),v,f,'none',keys,banks,dict(motion=models['motion']))
    if r['radio'].any():
        raise ValueError('Radio')
    r['valid']&=w['valid'][:,None]
    return r


def support(s,v,r,threshold=.6):
    n=len(s)
    goal,q=top(r,n)
    u=v.cumsum()
    i=np.arange(n)
    k=i[:,None]-np.arange(0,11,2)
    past=k>=before(s[:,2])[:,None]
    k=k.clip(0)
    near=abs((goal-u)[k]-(goal-u)[:,None])<=4.
    return goal,q,((q[k]>=threshold)&near&past).sum(1)


def follow(s,v,evidence,*,seconds=12,threshold=.6,count=2):
    loc,q,votes=evidence
    x=s[:,0]+1j*s[:,1]
    prev=x[0]
    # A flat correction cannot bridge a level change. The output remains speed bounded.
    active=-1
    aim=0j
    out=s.copy()
    for i in range(1,len(x)):
        if s[i,2]!=s[i-1,2] or i-active>=seconds*2:
            active=-1
        if active!=-1:
            aim+=v[i]
        if q[i]>=threshold and votes[i]>=count:
            if active==-1 or q[i]>=q[active]*np.exp(-(i-active)/8.):
                aim=loc[i]
                active=i
        dest=x[i]
        if active!=-1:
            diff=aim-x[i]
            fade=min(1.,(seconds*2-(i-active))/6.)
            dest+=.85*fade*diff*min(1.,18./max(1.e-8,abs(diff)))
        shift=dest-prev
        prev+=shift*min(1.,1.5/max(1.e-8,abs(shift)))
        out[i,:2]=prev.real,prev.imag
    return out


def compare(s,v,r):
    if (s.shape!=(len(v),3) or not np.isfinite(s).all() or not np.isfinite(v).all() or
        np.any(np.linalg.norm(np.diff(s[:,:2],axis=0),axis=1)>1.50001)):
        raise ValueError('Input path')
    a=support(s,v,series(r,'multi'))
    b=support(s,v,series(r,'single'))
    c=support(s,v,series(r,'multi'),threshold=.75)
    return dict(baseline=s,multi=follow(s,v,a),single=follow(s,v,b),
             once=follow(s,v,a,count=1),strict=follow(s,v,c,threshold=.75,count=3),
             short=follow(s,v,a,seconds=4),long=follow(s,v,a,seconds=24))
