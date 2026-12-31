"""Causal peak-derived steps and a weakly supervised distance-per-step model."""
import numpy as np
from scipy.signal import butter,sosfilt,lfilter
from collections import Counter

def diff(z):return np.diff(z,prepend=z[0])
def unit(z):return z/np.maximum(abs(z),1.e-10)
def avg(x,a):return lfilter([a],[1.,a-1.],x)
def distance_limit(z,r):return z*np.minimum(1.,r/np.maximum(abs(z),1.e-9))
def peak_channels(acc,start,n):
    # Zero-order hold. A local maximum is observed on the first falling sample, not at the peak.
    if n<1:raise ValueError('grid size')
    if n==1 or not len(acc):return np.zeros((n,3))
    t=start+np.arange(1,25*(n-1)+1)*.02
    src=acc[:,0]
    k=src.searchsorted(t,'right')-1
    valid=(k>=0)&(t-src[k]<=.14)&(src[k]>=start)
    mag=np.where(valid,np.linalg.norm(acc[k,1:],axis=1)-9.80665,0.)
    sos=butter(2,(.75,3.7),btype='bandpass',fs=50,output='sos')
    f=sosfilt(sos,np.clip(mag,-14.,14.))
    rms=np.sqrt(avg(f*f,.025))
    cand=np.flatnonzero((f[1:-1]>=np.maximum(.48,.83*rms[1:-1]))&(f[1:-1]>f[:-2])&
                         (f[1:-1]>=f[2:])&valid[:-2]&valid[1:-1]&valid[2:])+2
    last=-100
    peaks=np.zeros(len(f))
    for j in cand:
        if j-last>=15:peaks[j]=1.;last=j
    # Missing ticks do not generate peak evidence. After a gap the pace is shrunk to the prior.
    block=lambda z: np.r_[0.,z.reshape(-1,25).sum(1)]
    count=block(peaks)
    intensity=np.sqrt(block(f*f)/25)
    coverage=block(valid.astype(float))/25.
    return np.column_stack([count,intensity,coverage])

def features(p,peak):
    """One row per half second. First frame is a known origin."""
    n=len(p);inc=diff(p);speed=abs(inc)*2.
    count,rms,coverage=peak.T
    active=(coverage>.65)&(speed>.28)
    mass=count*active
    cadence=np.clip(2.*avg(mass,.34),.4,2.8)
    amplitude=np.clip(avg(rms,.34),0.,3.)
    pace=avg(speed,.34)
    design=mass[:,None]*np.column_stack([np.ones(n),cadence-1.65,
        amplitude-1.,pace-1.,np.square(cadence-1.65),np.tanh((rms-1.)*.7)])
    # Step headings come from the causal CNN-GRU motion, never GPS or label markers.
    heading=unit(inc)
    return design,heading,active

def samples(p,peaks,ix,y):
    """Aggregate vector distance bases over consecutive marks. Only train uses labels here."""
    x,u,active=features(p,peaks)
    m=np.r_[0,ix]
    z=np.r_[0j,y]
    length=abs(np.diff(z));dt=np.diff(m)*.5
    net=np.diff(np.cumsum(u[:,None]*x,axis=0)[m],axis=0)
    steps=np.diff(x[:,0].cumsum()[m])
    total=np.diff(np.cumsum(abs(diff(p)))[m])
    availability=np.diff(np.cumsum(peaks[:,2])[m])/np.maximum(np.diff(m),1)
    straight=abs(net[:,0])/np.maximum(steps,1)
    # Fit length along the predicted net direction to reduce absolute yaw sensitivity.
    x=(net*unit(net[:,0]).conj()[:,None]).real
    ok=(steps>=5)&(dt>=3)&(dt<=75)&(straight>.70)&(availability>.85)&(length>=2.5)
    ok&=(total>=length*.4)&(total<=length*2.5)&(length<2.5*dt)
    return x[ok]/steps[ok,None],length[ok]/steps[ok]

def train(rows):
    a=[];b=[];sites=[];counts=Counter()
    for s,p,peaks,ix,y in rows:
        x,r=samples(p,peaks,ix,y)
        counts[s]+=len(r)
        a.append(x);b.append(r);sites.extend([s]*len(r))
    assert all(v>=10 for v in counts.values())
    X=np.vstack(a);t=np.concatenate(b)
    weight=np.array([len(t)/(len(counts)*counts[s]) for s in sites])
    penalty=np.diag([12.,30.,25.,30.,55.,50.])
    prior=np.array([.67,0.,0.,0.,0.,0.])
    beta=prior.copy()
    for _ in range(12):
        w=weight*np.minimum(1.,.11/np.maximum(abs(t-X@beta),1.e-6))
        A=X.T*w
        beta=np.linalg.solve(A@X+penalty,A@t+penalty@prior)
    return dict(beta=beta.tolist(),segments=dict(counts),count=len(t),mae=float(abs(X@beta-t).mean()),
                flat_prior=float(abs(X@prior-t).mean()))

def stride(p,peak,beta):
    x,u,active=features(p,peak)
    n=x[:,0]
    d=n*np.clip(x@np.asarray(beta)/np.maximum(n,1),.30,1.20)
    # Preserve the primitive for missing data. Per-half-second increments follow observed steps.
    d=np.where(active,d,abs(diff(p)))
    return d,n,u
