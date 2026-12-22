"""Align recent fingerprint evidence to the present before moving the existing estimate."""
import numpy as np


def corrections(level,v,base,q,take,radius=6.):
    z,w=q['z'],q['w']
    if (z.shape!=w.shape or len(z)!=len(v) or v.ndim!=1 or base.shape!=v.shape
        or not np.isfinite(z).all() or not np.isfinite(w).all() or (w<0).any()
        or not np.isfinite(v).all() or not np.isfinite(base[np.isfinite(level)]).all()
        or radius<=0.):raise ValueError('Invalid correspondence')
    n=len(level)
    valid=np.isfinite(level)&~take
    change=~valid|np.r_[True,(level[1:]!=level[:-1])|~valid[:-1]]
    start=np.maximum.accumulate(np.where(change,np.arange(n),0))
    i=np.arange(n)
    ok_base=np.where(valid,base,0j)
    ramp=((i-start+1-4)/12.).clip(0.,1.)
    pos=np.cumsum(v)
    total=np.zeros(n,complex)
    scale=np.zeros(n)
    for age in range(5):
        j=(i-age).clip(0)
        offset=(z[j]+(pos[i]-pos[j])[:,None])-ok_base[:,None]
        grav=np.exp(-.5*(abs(offset)/radius)**2)*(abs(offset)<radius)
        weight=w[j]*grav
        moving=np.exp(-age/3.)*(i-age>=start)*valid
        total+=(offset*weight).sum(1)*moving
        scale+=moving
    return .45*ramp*total/scale.clip(.001)


def goal(d,base,q,radius=6.):
    level=np.where(np.isfinite(d['prior']).all(1),d['prior'][:,2],np.nan)
    return base+corrections(level,d['active'],base,q,d['take'],radius)
