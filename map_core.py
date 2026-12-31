"""Portable inference of Stage 12's map gait and fix admission modules only.

Input clock is 2 Hz. All complex positions are in the same local metric frame.
The full private map tracker supplies the intermediate guide and landing resets.
"""

from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.signal import lfilter


WEIGHTS = Path(__file__).resolve().parent / "map_weights"
BINS = np.linspace(0., 3., 31, dtype="f")
# Each key is the station held out in this fold. Never select by test score.
FOLDS = {'gangnam': {'train': 'ddp',
             'valid': 'wangsimni',
             'imu': 0.0,
             'step': 0.0,
             'gait': (0.45, 40.0),
             'threshold': 0.0,
             'map_gait_sha': '777b6bd5bd5e47d1d77b09e6ed64c8d114de113fcc957e856f6931b3a731f835',
             'intake_sha': '0ed76af4f83b2be7ac966a8289203a2aadb2b18a14ed6de50180f809d92cea18'},
 'ddp': {'train': 'wangsimni',
         'valid': 'gangnam',
         'imu': 0.3,
         'step': 0.3,
         'gait': (0.4, 12.0),
         'threshold': 0.05,
         'map_gait_sha': '19aa935f8b94823c18b9b5c1abd67be7109443fda10c1f6bb7aaf5237eb7a53d',
         'intake_sha': '3ec28d31ef0e46b6c035bf3302cba9a391e6baf3712623057498eaf803bc8240'},
 'wangsimni': {'train': 'gangnam',
               'valid': 'ddp',
               'imu': 0.15,
               'step': 0.3,
               'gait': (0.45, 40.0),
               'threshold': 0.0,
               'map_gait_sha': 'c30b32d1d6cb7ff77ac5ff21ec5a50fad2b5e79e1868eab2c49f18d4f03ee9e0',
               'intake_sha': 'ad2749be91e2ccb1ec767ea5f665f4426068fad784b0833a80384967f73c6dc6'}}


def load_weights(site):
    cfg = FOLDS[site]
    result = []
    for stage in ("map_gait", "intake"):
        path = WEIGHTS / stage / (site + ".npz")
        if sha256(path.read_bytes()).hexdigest() != cfg[stage + "_sha"]:
            raise ValueError("Checkpoint hash mismatch: " + str(path))
        with np.load(path, allow_pickle=False) as data:
            result.append(dict(data))
    return (*result, cfg.copy())


# Feature extraction and forward pass from stage12_fusion/map_gait/model.py.
def segment(a):
    return np.cumsum(a,axis=0)


def design(raw,steps):
    u=np.asarray(raw,complex)
    if u.ndim!=1 or not len(u) or not np.isfinite(u).all():raise ValueError('raw')
    n=len(u)
    s=np.asarray(steps,float) if steps is not None else np.full(n,np.nan)
    if s.shape!=(n,) or np.isinf(s).any() or np.any(s<0):raise ValueError('counter')
    good=np.isfinite(s);good[0]=False
    s=np.clip(np.where(good,s,0.),0.,4.)
    delta=np.diff(u,prepend=u[0])
    v=np.minimum(2.*abs(delta),3.)
    moving=v>.14
    j=np.arange(n);lag=np.maximum(0,j-1)
    still=~moving & ~moving[lag]
    start=np.maximum.accumulate(np.where(still,j,0))
    age=j-start
    axis=delta/np.maximum(abs(delta),.03)
    rotate=(axis*axis[lag].conj()).real
    h=np.r_[0,np.abs(np.diff(v))]
    col=[v,np.log(v+.06),moving,s,good,v[lag],h,rotate,np.minimum(age,20)]
    bank=segment(np.column_stack([v,v*v,moving,h,s,good,s*s,delta.real*2,delta.imag*2]))
    existing={}
    for width in (3,8,16,34,82,180):
        left=np.maximum(j-width,0)
        dur=np.maximum(1,j-left)
        val=bank-bank[left]
        speed,power,act,bump,stepsum,support,spow,dx,dy=val.T
        mean=speed/dur
        freq=2*stepsum/np.maximum(1,support)
        col.extend([mean,np.sqrt(np.maximum(0.,power/dur-mean**2)),act/dur,bump/dur,freq,
                    support/dur,spow/dur,np.hypot(dx,dy)/(speed+.05),v-mean,
                    speed/(2.*stepsum+1.),mean-.68*freq])
        existing[width]=freq
    left=np.maximum(start,j-10)
    q=bank-bank[left]
    cnt=q[:,5]
    cadence=np.clip(2*q[:,4]/np.maximum(cnt,1.),0.,3.8)
    support=np.clip(cnt/9.,0.,1.)*(good.astype(float)*.5+.5)
    support*=np.clip(cadence/.65,0.,1.)
    col.extend([cadence,support,existing[3]-existing[16],existing[8]-existing[82]])
    return np.column_stack(col).astype('f'),v,cadence,support


def infer(x,m,exact=False):
    def mm(x,y):
        return np.einsum('ij,jk->ik',x,y,optimize=False) if exact else x@y
    a=np.clip((x-m['center'])/m['scale'],-6.,6.)
    h=np.maximum(0.,mm(a,m['A'])+m['a'])
    h2=np.maximum(0.,mm(h,m['B'])+m['b'])
    out=mm(h2,m['C'])+m['c']
    p=out[:,:-1]
    p=np.exp(p-p.max(1,keepdims=True))
    p/=p.sum(1,keepdims=True)
    return p,out[:,-1],(a,h,h2)


def heads(x,m):
    p,w,_=infer(x,m,True)
    speed=np.sum(p*BINS,axis=1)
    length=np.clip(w,.20,1.25)
    std=np.sqrt(np.maximum(0.,np.sum(p*(BINS**2),axis=1)-speed**2))
    return speed,length,std


def blend(v,cad,support,outputs,imu,step):
    main,length,std=outputs
    from_step=np.clip(length*cad,0.,3.)
    speed=(1.-imu)*main+imu*v+step*support*(from_step-main)
    # An observation at t=0 has no elapsed distance.
    speed[0]=0.
    conf=np.exp(-std*2.-.6*abs(speed-main))*(.7+.30*support)
    conf[0]=0.
    return dict(speed=speed,cadence=cad,stride=length.astype(float),confidence=conf)


# Position fix features and gait correction from the original release.
def unit(x):return x/np.maximum(abs(x),1.e-7)


def diff(x):return np.diff(x,prepend=x[0])


def norm(x,r):return x*np.minimum(1.,r/np.maximum(1.e-7,abs(x)))


def direction(d):
    j=np.arange(len(d));u=np.cumsum(d)
    v=u-u[np.maximum(0,j-5)]
    v=np.where(abs(d)>.075,d,v)
    last=np.maximum.accumulate(np.where(abs(v)>.04,j,0))
    return np.where(j-last<=6,unit(v[last]),0.)


def drift(x,a,run):
    # Same analytic decay with explicit landing reset.
    q=lfilter([1.],[1.,-a],x)
    j=np.arange(len(run))
    return q-q[run]*a**(j-run)


def vectors(p,o):
    i=np.asarray(o['index'],int);z=o['z'];s=o['acc']
    if not len(i):return None
    if np.any(np.diff(i)<=0) or i[0]<0 or i[-1]>=len(p):raise ValueError('observation clock')
    prior=np.maximum(i-8,0)
    u=p[i]-p[prior]
    total=np.cumsum(abs(diff(p)))
    d=z-p[i]
    cols=[s,np.log1p(i),abs(u),abs(d),abs(p[i]-p[0]),abs(z-p[0]),total[i],abs(u)/(.1+total[i]-total[prior])]
    j=np.arange(len(i))
    for lag in (1,2,4,8):
        k=np.maximum(0,j-lag)
        v=p[i]-np.where(j>=lag,p[i[k]],p[0])
        w=z-np.where(j>=lag,z[k],p[0])
        dt=np.maximum(.5,.5*(i-np.where(j>=lag,i[k],0)))
        n=np.where(j>=lag,s[k],0.)
        err=w-v;h=unit(v).conj()
        cols.extend([n,dt,abs(v),abs(w),abs(err),abs(err)/(1.+s+n),abs(w)/dt,abs(v)/dt,
            (w*h).real,(unit(w)*h).real,abs((w*h).imag),abs(d)-np.where(j>=lag,abs(d[k]),0.)])
    return np.column_stack(cols).astype('f')


def forest(trees, x):
    """Portable version of stage8_progress/native.cpp::forest, no DLL or pickle."""
    x = np.asarray(x, np.float32)
    if x.ndim != 2 or x.shape[1] != int(trees["cols"]) or not np.isfinite(x).all():
        raise ValueError("invalid intake features")
    out = np.full(len(x), float(trees["init"][0]))
    offsets = trees["offsets"]
    for lo, hi in zip(offsets[:-1], offsets[1:]):
        nodes = trees["rows"][lo:hi]
        leaf = np.zeros(len(x), dtype=np.intp)
        for _ in range(len(nodes)):
            idx = np.flatnonzero(nodes[leaf, 5] == 0)
            if not len(idx):
                break
            rows = nodes[leaf[idx]]
            left = x[idx, rows[:, 0].astype(np.intp)] <= rows[:, 1]
            leaf[idx] = np.where(left, rows[:, 2], rows[:, 3]).astype(np.intp)
        else:
            raise ValueError("invalid decision tree")
        out += nodes[leaf, 4]
    return out


def observe(raw, steps, fixes, weights):
    """Return gait outputs and admitted observations, never access the reference."""
    gait_net, trees, cfg = weights
    raw = np.asarray(raw, dtype=complex)
    features, v, cadence, support = design(raw, steps)
    gait = blend(v, cadence, support, heads(features, gait_net), cfg["imu"], cfg["step"])
    index, z, acc = (np.asarray(fixes[k]) for k in ("index", "z", "acc"))
    if (index.ndim != 1 or index.shape != z.shape or index.shape != acc.shape
            or (len(index) and (index.dtype.kind not in "iu" or index[0] <= 0
                              or index[-1] >= len(raw) or np.any(index[1:] <= index[:-1])))
            or not np.isfinite(z).all() or not np.isfinite(acc).all() or np.any(acc <= 0)):
        raise ValueError("invalid fixes")
    obs = dict(index=index.astype(np.int64), z=z.astype(complex), acc=acc.astype(float))
    cols = vectors(raw, obs)
    gains = np.empty(0) if cols is None else forest(trees, cols)
    accepted = {k: value[gains >= cfg["threshold"]] for k, value in obs.items()}
    return gait, accepted, gains


def guide(raw, base, speed, cfg, landing=None):
    """Stage 12 correction before graph projection. The baseline uses accepted fixes."""
    raw = np.asarray(raw, complex)
    base = np.asarray(base, complex)
    speed = np.asarray(speed, float)
    j = np.arange(len(raw))
    start = np.zeros(len(raw), int) if landing is None else np.asarray(landing, int)
    if (raw.ndim != 1 or not len(raw) or raw.shape != base.shape or raw.shape != speed.shape
            or start.shape != j.shape or not np.isfinite(raw + base + speed).all()
            or not np.array_equal(start, np.maximum.accumulate(np.where(j == start, j, 0)))):
        raise ValueError("invalid guide, speed or landing")
    gain, tau = cfg["gait"]
    d = diff(raw)
    d[j == start] = 0
    shift = gain * direction(d) * np.clip(.5 * speed - abs(d), -.8, .8)
    shift[start == j] = 0
    return base + norm(drift(shift, np.exp(-.5/tau), start), 8.)
