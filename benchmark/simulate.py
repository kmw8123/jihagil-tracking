"""Offline generation only. Never expose truth or identifiers to an estimator."""
from functools import lru_cache
import hashlib
import numpy as np
from scipy.signal import lfilter
from .receipt import app_mask
from .stations import ROOT, walks

STEPS=np.array([1,2,3,4,4,5,6,7,8,10])

def seed(*values):
    return int(hashlib.sha256(str(values).encode()).hexdigest()[:12],16)

def check(ok,reason):
    if not ok:raise ValueError(reason)

def complex2(x):return x[:,0]+1j*x[:,1]

@lru_cache(maxsize=3)
def donors(part='test'):
    if part not in ('train','valid','test'):raise ValueError(part)
    with np.load(ROOT/(part+'-ratios.npz'),allow_pickle=False) as z:
        bank={}
        for key in z.files:
            a=z[key]
            x=np.repeat(a[:,1]+1j*a[:,2],a[:,0].astype(int))
            if len(x)>20:bank[key]=x
        return bank

def checksum(t, raw, pressure, obs):
    h = hashlib.sha256()
    for x in (t, raw, pressure, obs['index'], obs['z'], obs['acc']):
        h.update(x.dtype.str.encode())
        h.update(str(x.shape).encode())
        h.update(np.ascontiguousarray(x).tobytes())
    return h.hexdigest()

STYLES = ('mixed','lag','freeze','jump','bias','blackout')

def observed(truth,s,rng,style):
    n=len(s)
    if not n:return np.empty(0,complex),np.empty(0),np.zeros(0,bool)
    dt=np.diff(s,prepend=0.)
    scale=rng.lognormal(0.,.35)
    acc=np.full(n,13.*scale*np.clip(rng.lognormal(0.,.23),.55,2.))
    x=rng.normal(size=(4,n))
    bias=(x[0]+1j*x[1])*6.2*scale
    transient=(x[2]+1j*x[3])*1.25*scale
    decay=np.exp(-dt/65.)
    f=rng.uniform(size=(6,n))
    response=rng.uniform(.15,.32)
    missing=np.zeros(n,bool)
    freeze=blackout=-1.
    current=truth[0]
    z=np.empty(n,complex)
    for j in range(n):
        d=dt[j]
        if j:bias[j]=decay[j]*bias[j-1]+np.sqrt(1-decay[j]**2)*bias[j]
        if style in ('mixed','lag') and f[0,j]<1-np.exp(-d/32):
            response=rng.uniform(.09,.245) if style=='lag' or f[5,j]<.82 else rng.uniform(.65,1.)
        if style=='lag':response=min(.16,response)
        follow=1-(1-response)**(d/5) if style in ('mixed','lag') else 1.
        current+=follow*(truth[j]-current)
        z[j]=current+bias[j]+transient[j]
        acc[j]=np.clip(round(acc[j]*(.78+.44*f[3,j])),3,80)
        if style in ('freeze','mixed') and j and s[j]>freeze:
            if f[1,j]<1-np.exp(-d/(38 if style=='freeze' else 165)):
                freeze=s[j]+rng.uniform(10,95 if style=='freeze' else 32)
        if style in ('mixed','blackout') and s[j]>blackout:
            if f[2,j]<1-np.exp(-d/(47 if style=='blackout' else 290)):
                blackout=s[j]+rng.uniform(10,82 if style=='blackout' else 28)
        if s[j]<=freeze:
            z[j],acc[j]=z[j-1],acc[j-1]
        elif style in ('mixed','jump') and f[4,j]<(.15 if style=='jump' else .026):
            z[j]+=np.exp(2j*np.pi*rng.random())*rng.uniform(12,52)
            if f[3,j]<.45:acc[j]=rng.uniform(38,90)
        missing[j]=s[j]<=blackout
    return z,acc,missing

def simulate(t,truth,token,rep,style):
    check(style in STYLES and t[0]==0 and len(t)==len(truth),'scenario input')
    rng=np.random.default_rng(seed('s4gap',token,rep))
    gaps=np.concatenate([rng.permutation(STEPS) for _ in range(1+int(t[-1]//50))])
    s=np.cumsum(gaps)
    s=s[s<=t[-1]]
    i=np.searchsorted(t,s)
    check(np.all(t[i]==s),'0.5 second clock')
    z,a,miss=observed(truth[i],s,np.random.default_rng(seed('s4noise',token,rep,style)),style)
    i,z,a=i[~miss],z[~miss],a[~miss]
    keep=app_mask(t[i],z,a,origin_m=truth[0])
    meta=dict(requested=len(s),received=len(i),accepted=int(keep.sum()),
              seconds=int(s[-1]) if len(s) else 0,mean_gap=float(s[-1]/len(s)) if len(s) else 0.,
              max_gap=int(max(gaps[:len(s)],default=0)),error_sum=float(abs(z-truth[i]).sum()),
              accepted_error_sum=float(abs(z[keep]-truth[i[keep]]).sum()),
              used_max=float(np.diff(np.r_[0.,t[i[keep]],t[-1]]).max()))
    return dict(index=i[keep],z=z[keep],acc=a[keep]),meta

def stream(t,gt,key,rep,scenario):
    if scenario=='mixed':return simulate(t,gt,key,rep,'mixed')[0]
    rng=np.random.default_rng(seed('s4gap',key,rep))
    s=np.concatenate([rng.permutation(STEPS) for _ in range(1+int(t[-1]//50))]).cumsum()
    s=s[s<=t[-1]]
    i=np.searchsorted(t,s)
    style='mixed' if scenario=='bounded' else scenario
    rng=np.random.default_rng(seed('s4noise',key,rep,style))
    z,a,_=observed(gt[i],s,rng,style)
    assert np.diff(np.r_[0.,t[i],t[-1]]).max()<=10.
    return dict(index=i,z=z,acc=a)

def sensors(ref,donors,rep):
    n=len(ref['t'])
    rng=np.random.default_rng(seed('motion',ref['id'],rep))
    token=sorted(donors)[rng.integers(len(donors))]
    source=donors[token]
    i=rng.integers(len(source))
    ratio=source[(np.arange(n)+i)%len(source)]
    # A complex ratio rotates and scales a horizontal step without using the next target.
    step=np.diff(complex2(ref['xy']),prepend=complex2(ref['xy'])[0])
    d=step*ratio
    d=d*np.minimum(1.,1.5/np.maximum(abs(d),1.e-8))
    d+=.02*(rng.normal(size=n)+1j*rng.normal(size=n))
    d[0]=0.
    # Height equivalent of a slowly varying disturbance plus white measurement noise.
    bias=lfilter([.075],[1.,-.988],rng.normal(size=n))
    perturb=bias+rng.normal(size=n)*.16
    p=ref['pressure']*np.exp(-perturb/8434.5)
    return np.cumsum(d)+complex2(ref['xy'])[0],p,token

def footsteps(r,rep):
    """Noisy detected steps per 0.5 s, starting with zero. NaN = unavailable.

    The first few draws describe one synthetic wearer per replay. The tracker
    has no access to those draws, the random seed, or a walk identifier.
    """
    xy=np.asarray(r['xy'],float)
    if xy.ndim!=2 or xy.shape[1]!=2 or not len(xy) or not np.isfinite(xy).all():
        raise ValueError('finite n by 2 reference positions required in simulator')
    n=len(xy)
    dx=np.linalg.norm(np.diff(xy,axis=0,prepend=xy[:1]),axis=1)
    if 'height' in r:
        h=np.asarray(r['height'],float)
    elif 'pressure' in r:
        p=np.asarray(r['pressure'],float)
        h=8434.5*np.log(p[0]/p)
    else:h=np.zeros(n)
    if h.shape!=(n,) or not np.isfinite(h).all():raise ValueError('height')
    rise=np.abs(np.diff(h,prepend=h[0]))
    grade=np.minimum(1.,rise/np.maximum(.02,dx))
    payload=('stage10-counter-v1|'+str(r['id'])+'|'+str(rep)).encode()
    rng=np.random.default_rng(int.from_bytes(hashlib.sha256(payload).digest()[:12],'little'))
    # Assumed variability, not empirically fitted physical constants.
    normal_rate=rng.uniform(1.65,2.12)
    normal_speed=rng.uniform(1.16,1.47)
    power=rng.uniform(.45,.78)
    missed=rng.uniform(.01,.095)
    phase=rng.random()
    fail=rng.uniform(.0007,.004)
    delay=rng.uniform(.04,.37)
    fields=rng.random((n,10))
    # Smooth wearer-to-wearer changes in cadence at a fixed speed.
    from scipy.signal import lfilter
    variation=lfilter([.04],[1.,-.94],fields[:,0]*2.-1.)
    # Steeper horizontal runs have shorter steps. No steps from pure lift motion.
    speed=2.*dx
    rate=normal_rate*(speed/normal_speed)**power*(1.+variation)*(1.+.75*grade)
    rate=np.where(speed<.08,0.,np.clip(rate,.42,3.85))
    cycles=np.floor(phase+np.cumsum(.5*rate))
    contacts=np.diff(cycles,prepend=np.floor(phase))
    measured=((contacts>0)&(fields[:,1]>=missed)).astype(float)
    measured+=((contacts>1)&(fields[:,2]>=missed))
    measured+=fields[:,3]<.009
    # Detector latency and missed reports are independent of simulator GPS errors.
    held=(fields[:,4]<delay)&(measured>0)
    measured=measured-held+np.r_[False,held[:-1]]
    i=np.arange(n)
    lost=np.maximum.accumulate(np.where(fields[:,5]<fail,i+2+(fields[:,6]*10).astype(int),-1))
    measured[lost>=i]=np.nan
    measured[0]=0.
    return measured

def warp(r):
    rng=np.random.default_rng(seed('variable-walk',r['id']))
    # Apply nonuniform time to flat walking only. Keep every facility and vertical frame.
    f=r['floor'];paid=r['paid'];xy=complex2(r['xy'])
    flat=np.isfinite(f)&(f==np.roll(f,1))&(paid==np.roll(paid,1))
    flat&=(abs(xy-np.roll(xy,1))>.1)&(abs(xy-np.roll(xy,1))<.78)
    flat[0]=False
    for idx,*_ in r['events']:flat[max(0,idx-8):idx+9]=False
    bounds=np.flatnonzero(np.diff(np.r_[False,flat,False].astype(int))).reshape(-1,2)
    longest=max([b-a for a,b in bounds]+[0])
    half=[0];start=1;reversal=None
    for a,b in bounds:
        half.extend(range(start,a));start=b
        factor=rng.uniform(.57,1.65)
        intervals=int(np.ceil((b-a)/factor))
        phase=np.linspace(a-1,b-1,intervals+1)[1:]
        if b-a==longest and longest>=16 and reversal is None:
            mid=len(phase)//2;back=min(10,mid)
            half.extend(phase[:mid+1]);left=len(half)
            half.extend([phase[mid]]*10)
            half.extend(phase[mid-back:mid][::-1])
            half.extend(phase[mid-back+1:mid+1])
            reversal=(left,len(half));half.extend(phase[mid+1:])
        else:half.extend(phase)
    half.extend(range(start,len(xy)))
    half=np.asarray(half)
    ids=half.astype(int);pt=np.interp(half,np.arange(len(xy)),xy)
    assert np.nanmax(abs(np.diff(pt)))<1.51
    ev=r['events'].copy()
    for row in ev:
        row[0]=np.flatnonzero(half==row[0])[0]
    return dict(t=np.arange(len(ids))*.5,xy=np.c_[pt.real,pt.imag],pressure=r['pressure'][ids],
                floor=f[ids],paid=paid[ids],events=ev,id=r['id']+'-timing'),reversal
