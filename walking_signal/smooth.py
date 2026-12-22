"""Filter recent signal hypotheses in a reference frame that moves with the person."""
import numpy as np


def recent(d,z):
    level=d['prior'][:,2]
    valid=np.isfinite(d['prior']).all(1)
    reset=~valid|np.r_[True,(level[1:]!=level[:-1])|~valid[:-1]]
    start=np.maximum.accumulate(np.where(reset,np.arange(len(z)),0))
    j=np.maximum(np.arange(len(z))[:,None]-np.arange(5),start[:,None])
    total=np.cumsum(d['v'])
    loc=z[j]+(total[:,None]-total[j])
    # Component-wise median ignores up to two isolated excursions in a 5-tick window.
    return np.median(loc.real,axis=1)+1j*np.median(loc.imag,axis=1)


def powered(p):
    if not np.isfinite(p).all() or (p<0.).any():raise ValueError('Bad probabilities')
    return p*np.sqrt(5.*p)
