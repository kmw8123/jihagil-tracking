"""Predict the joint validity of a map fix independently of the existing display."""
import numpy as np
from floors.model import smooth
from . import check

CUTS=(.5,.6,.7,.8,.85,.9,.925,.95,.975,.99,1.01)


def measure(w,r):
    v=w['v']
    n=len(v)
    i=np.arange(0,n,2)
    mass=r['mass']
    best=mass.argmax(1)
    j=np.arange(len(best))
    one=j,best
    z=r['z'][one]
    mark=r['levels'][best]
    x=r['x'][one]
    top=mass[one]
    margin=top-np.sort(mass,axis=1)[:,-2]
    u=v.cumsum()[i]
    drift=np.r_[0.,abs(np.diff(z-u))]
    speed=np.r_[0.,abs(np.diff(z))]
    same=np.r_[True,np.diff(mark)==0].astype(float)
    mag=np.isfinite(w['mag'][i]).all(1).astype(float)
    valid=w['valid'][i].astype(float)
    vec=[top,margin,x[:,4],x[:,5],abs(x[:,6]),x[:,7],np.sum(mass**2,axis=1)]
    for win in (1,3,6,12,24):
        k=np.maximum(0,j-win)
        stats=smooth(np.c_[mag,valid,np.minimum(30.,drift),drift<2.,same,
                 top,x[:,5],np.minimum(speed,20.),abs(v[i])],win)
        vec.extend(stats.T)
        vec.extend([smooth(mass,win)[one],np.minimum(60.,abs(z-z[k]-u+u[k])),
                    np.minimum(60.,abs(u-u[k]))])
    a=np.column_stack(vec)
    check(np.isfinite(a).all() and a.shape==(len(i),67),'Joint features')
    return a,z,mark


def expand(w,z,level,prob):
    v=w['v']
    n=len(v)
    point=np.repeat(z,2)[:n]
    point[1::2]+=v[1::2]
    score=np.repeat(np.asarray(prob,float),2)[:n]
    score[~(w['valid']&np.repeat(w['valid'][::2],2)[:n])]=0.
    return point,np.repeat(level,2)[:n],score


def limit(z,a):
    return z*min(1.,a/max(abs(z),1.e-12))


def apply(s,obs,cut,pressure,immediate=False):
    check(cut in CUTS and np.isfinite(s).all(),'Settings')
    z=s[:,0]+1j*s[:,1]
    center,f,conf=obs
    check(len(s)==len(center)==len(f)==len(conf),'Alignment')
    use=conf>=cut
    fix=z.copy()
    layers=s[:,2].copy()
    count=0
    for i in range(1,len(z)):
        if not use[i] or f[i]!=f[i-1] or s[i,2]!=s[i-1,2]:
            count=0
        count+=int(use[i])
        if not pressure and use[i] and (immediate or count>=12):
            layers[i]=f[i]
        if immediate:
            if use[i] and f[i]==layers[i]:
                fix[i]=center[i]
            continue
        rel=fix[i-1]-z[i-1] if layers[i-1]==layers[i] else 0j
        step=z[i]-z[i-1]
        ok=count>=4 and f[i]==layers[i]
        wanted=limit(center[i]-z[i],9.) if ok else 0j
        shift=rel+limit(wanted-rel,.68)
        # For ordinary movement, never exploit a jump in the prior as extra step budget.
        move=limit(step+shift-rel,max(1.5,abs(step)))
        fix[i]=fix[i-1]+move if layers[i-1]==layers[i] else z[i]
    return np.c_[fix.real,fix.imag,layers]
