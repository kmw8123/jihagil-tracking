"""Half-second bearing reconstruction without labels, GNSS or Wi-Fi."""
import numpy as np
from scipy.signal import lfilter
from tracking.motion import at, HZ, N, norm
from tracking.attitude import integrate
from compass.features import observe
from heading_drift.model import variants


def check(ok, message):
    if not ok:
        raise ValueError(message)


def unit(z):
    return np.exp(1j*np.angle(z))


def hidden(dt):
    return (dt % 60 >= 15) & (dt % 60 < 45)


def bearing(up, magnetic):
    """East and north projections of the screen's top, with a quality weight."""
    e=np.cross(magnetic,up)
    h=norm(e)
    e=e/np.maximum(1.e-8,h[:,None])
    n=np.cross(up,e)
    top=e[:,1]+1j*n[:,1]
    b=norm(magnetic)
    quality=np.clip((h-3.)/12.,0,1)*np.clip(1.-abs(b-48.)/48.,.05,1.)
    ok=(b>3)&(b<300)&(abs(top)>.25)&(norm(up)>.99)
    return np.where(ok,top*quality,0j)


def sensors(t,t0,acc,gyr,mag):
    """Same gyro integration and 50 Hz timing as tracking.attitude.propagate."""
    check(len(t)>0 and np.allclose(t-t0,.5*np.arange(1,len(t)+1),rtol=0,atol=1.e-7),'Sampling times')
    for a,size in ((acc,4),(gyr,4),(mag,5)):
        check(a.ndim==2 and a.shape[1]==size and np.isfinite(a).all() and
              np.all(np.diff(a[:,0])>=0),'Invalid sensor channel')
    sample=t[:,None]-np.arange(N-1,-1,-1)[None,:]/HZ
    grid=np.r_[t0-np.arange(3*N-1,-1,-1)/HZ,sample.ravel()]
    a,va=at(acc,grid,.16)
    w,vw=at(gyr,grid,.16)
    m,vm=at(mag,grid,.25)
    r=integrate(w)
    k=1.-np.exp(-1./HZ)
    u=lfilter([k],[1.,k-1],(r@a[...,None])[...,0],axis=0)
    u/=np.maximum(.01,norm(u)[:,None])
    up=(r.transpose(0,2,1)@u[...,None])[...,0]
    c=up[:,1]
    rot=np.sum(w*up,axis=1)
    rate=np.where(abs(c)<.92,(rot-c*w[:,1])/np.maximum(.15,1-c*c),rot)
    good=va&vw
    turn=np.where(good,rate.clip(-5,5),0)[3*N:].reshape(-1,N).sum(1)/HZ
    phase=np.cumsum(turn)-.5*turn
    rel=np.exp(1j*phase)
    b=bearing(up,m[:,1:])
    b=np.where(vm&good,b,0j)[3*N:].reshape(-1,N)
    angles=phase[:,None]+turn[:,None]*(np.arange(1,N+1)/N-.5)
    ref=(b*np.exp(-1j*angles)).mean(1)
    columns=[]
    for tau in (1.5,8.,36.):
        k=1.-np.exp(-.5/tau)
        p=lfilter([k],[1.,k-1],ref)
        columns.append(rel*p/np.maximum(.04,abs(p)))
    return dict(t=t,turn=turn,rel=rel,x=np.column_stack(columns),mag=abs(ref)>.01,
                gyro=good[3*N:].reshape(-1,N).mean(1)>.7)


def old(d,a):
    """Existing direct fallback. Confidence and exposure use raw rows after masking."""
    t=d['t']
    o=dict(t=t,X=np.zeros((len(t),86)),turn=d['turn'])
    feat,az,conf=observe(a,o)
    bias=lfilter([.018],[1.,-.982],az*d['rel'].conj()*conf)
    state=variants(o,dict(turn=d['turn'],gyro=d['rel'],az=bias),a)[0]['direct']
    return state['gyro']*unit(state['az']),(conf>.1)&(feat[:,-1]>.1)


def basis(d,step,times,z):
    j=d['t'].searchsorted(times,side='right')
    check(j[0]==0 and np.all(np.diff(j)>0) and len(z)==len(j),'Training markers')
    seg=np.diff(z)
    dist=abs(seg)
    valid=(dist>=4)&(np.diff(times)>=2)
    def diff(y):
        return np.diff(np.r_[0j,np.cumsum(step*y)][j])
    cols=np.column_stack([diff(v) for v in d['x'].T])
    rows=valid&(np.linalg.norm(cols,axis=1)>1.)
    pair=None
    if valid[0]:
        first=diff(d['rel'])[0]
        if abs(first)>=2:
            pair=unit(seg[0]*first.conjugate())
    return cols[rows]/dist[rows,None],unit(seg[rows]),pair


def fit(rows):
    """Equal total contribution per eligible walk; complex ridge to preserve rotations."""
    gram=np.zeros((3,3),complex)
    rhs=np.zeros(3,complex)
    n=0
    for x,y in rows:
        if len(y):
            gram+=x.conj().T@x/len(y)
            rhs+=x.conj().T@y/len(y)
            n+=1
    check(n>0,'No eligible walks')
    return np.linalg.solve(gram+.035*n*np.eye(3),rhs)


def seed(start,refs):
    """Training departure offsets in a 20 m neighborhood of the given start only."""
    if not refs:
        return 1+0j,False
    q=np.array([s for s,v in refs])
    scale=np.array([111320.,111320.*np.cos(np.deg2rad(start[0]))])
    r=norm((q[:,:2]-start[:2])*scale)
    w=np.where((r<=20.)&(q[:,2]==start[2]),np.exp(-.5*(r/6.)**2),0.)
    b=w@np.array([v for s,v in refs])
    return (unit(b),True) if abs(b)>.15*w.sum() else (1+0j,False)


def recover(d,a,coef,initial):
    prev,use=old(d,a)
    ix=np.arange(len(prev))
    last=np.maximum.accumulate(np.where(use,ix,-1))
    anchor=np.maximum(last,0)
    rel=d['rel']
    seen=last>=0
    decay=np.where(seen,np.exp(-.5*(ix-last)/30.),0.)
    locked=rel*prev[anchor]*rel[anchor].conjugate()
    restored=[]
    for z,prior in ((d['x'][:,1],1+0j),(d['x']@coef,initial)):
        b=np.where(abs(z)>.01,unit(z),np.where(seen,locked,prior*rel))
        out=unit(decay*locked+(1.-decay)*b)
        restored.append(np.where(use,prev,out))
    return dict(direct=prev,magnetic=restored[0],learned=restored[1]),use
