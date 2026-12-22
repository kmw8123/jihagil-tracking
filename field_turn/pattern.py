"""Compare rotation-corrected field strength and spatial turn signatures at equal stride offsets."""
import numpy as np
from stride_field.signature import HORIZON,WIDTH,TOP,profile,unit,stack,pick,search,pair_features
from .inertial import normalize


def signed(a,b,up):
    """Direction of a to b around local up, independent of device starting pose."""
    a=normalize(a-(a*up).sum(-1,keepdims=True)*up)
    b=normalize(b-(b*up).sum(-1,keepdims=True)*up)
    return (a*b).sum(-1)+1j*(np.cross(a,b)*up).sum(-1)


def spatial(v,level,d):
    r=profile(v,level,d['mag'],d['valid'])
    t=np.arange(len(v))
    arc=np.cumsum(abs(v))
    j=(t[:,None]-np.arange(HORIZON)).clip(0)
    distance=np.round(arc[t,None]-arc[j],6)
    want=np.arange(WIDTH)
    k=(distance[:,:,None]<want).sum(1)
    b=(t[:,None]-k).clip(0)
    a=np.minimum(t[:,None],b+1)
    left=np.round(arc[t,None]-arc[a],7)
    gap=np.round(arc[a]-arc[b],7)
    alpha=((want-left)/gap.clip(1.e-7)).clip(0.,1.)
    live=(r['valid']&d['usable'][a]&d['usable'][b]&
          (d['span'][b]==d['span'][t,None])&d['usable'][t,None])
    x=d['horizontal']
    h=x[a]+alpha[:,:,None]*(x[b]-x[a])
    up=d['up'][t,None]
    live&=(abs((h*up).sum(2))<.45)&(np.linalg.norm(h,axis=2)>.6)
    # Basis is the present field. It is not an absolute magnetic heading.
    relative=signed(h,h[:,0:1],up)
    valid=live&live[:,:1]
    relative=np.where(valid,relative,0j).astype('c8')
    r.update(phase=relative,enabled=valid)
    return r


def turn(r,lag):
    z=r['phase']
    ok=r['enabled'][:,lag:]&r['enabled'][:,:-lag]
    return np.where(ok,z[:,lag:]*z[:,:-lag].conj(),0j),ok


def encode(r):
    # Let an unchanging field supply little directional evidence.
    features=[]
    for lag in (1,4):
        v,valid=turn(r,lag)
        features.extend([np.where(valid,v.real-1.,0.),v.imag])
    x=np.tanh(np.column_stack(features)*2.)
    weight=np.linalg.norm(x,axis=1,keepdims=True).clip(1.25)
    return dict(r,emb=np.c_[r['emb'],.84*x/weight].astype('f4'))


def compare(q,b,ix):
    cols=[]
    for lag in (0,1,4):
        if lag:
            u,a=turn(q,lag)
            # Gather first, avoiding a pass over unrelated floors in the survey.
            data=pick({k:b[k] for k in ('phase','enabled')},ix.ravel())
            w,c=turn(data,lag)
            v=w.reshape(*ix.shape,-1)
            ok=c.reshape(*ix.shape,-1)&a[:,None]
        else:
            u,v=q['phase'],b['phase'][ix]
            ok=q['enabled'][:,None]&b['enabled'][ix]
        for size in (6,WIDTH):
            mask=ok[:,:,:size-lag]
            n=mask.sum(2)
            x=u[:,None,:size-lag]
            y=v[:,:,:size-lag]
            delta=x*y.conj()
            def average(value):
                return np.where(mask,value,0.).sum(2)/n.clip(1)
            cols.extend([n,average(abs(x-y)),abs(average(delta)),average(abs(1.-x)),
                         average(abs(1.-y)),average((abs(x-y)<.25).astype(float))])
    return np.stack(cols,-1).astype('f4')


def query(q,b,angles):
    ix,use,s=search(q,b)
    x,ok=pair_features(q,b,ix,s,use)
    if angles:
        x=np.concatenate((x,compare(q,b,ix)),2)
    return b['z'][ix],ok&use,x
