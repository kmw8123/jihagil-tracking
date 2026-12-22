"""Causal radio-specific inputs and dispatch. Half-second ticks, no label metadata."""
from functools import lru_cache
import numpy as np
from signal_match.features import history
from .learn import filename,centers,SITES,load


@lru_cache(None)
def expert(year):
    if year not in SITES:return None
    return load(filename(year)),load(centers(year))['points']


def modalities(raw,width):
    radio=raw[:,width:]
    span=radio.shape[1]//2
    if span<=6 or 2*span!=radio.shape[1]:raise ValueError('Radio columns')
    current=radio[:,:span]
    wifi=(current[:,:-6]>0.).any(axis=1)
    b=current[:,-6:]
    ble=b[:,-1]>0.
    # Drop Wi-Fi *before* normalizing BLE's 6-second history.
    mean=history(b,12)/np.maximum(1.,history(ble[:,None].astype(float),12))
    x=np.zeros_like(raw)
    x[:,:width]=raw[:,:width]
    x[:,width+span-6:width+span]=b
    x[:,-6:]=mean
    return wifi,ble,x


def renewed(wifi):
    # Only a return after at least twelve consecutive missing ticks triggers
    # a bounded boost. No earlier predictions are changed.
    n=len(wifi)
    i=np.arange(n)
    last=np.maximum.accumulate(np.where(wifi,i,-1))
    prev=np.r_[-1,last[:-1]]
    eligible=wifi & (i-prev>12)
    since=i-np.maximum.accumulate(np.where(eligible,i,-12))
    return wifi&(since<12)


def dispatch(full,field,special,wifi,ble):
    # Choice IDs are local to this replay and never become training inputs.
    # 0 = field-only, 1 = full, 2 = BLE-specific, 3 = full after a long gap.
    old=(wifi|ble).astype(np.int8)
    plain=wifi.astype(np.int8)
    rule=plain.copy()
    if special is not None:rule[ble&~wifi]=2
    extra=rule.copy()
    extra[renewed(wifi)]=3
    return dict(prior=old,magnetic=plain,specialist=rule,renewed=extra)


def combine(full,field,special,choice):
    a,p=full
    b,q=field
    if len(p)!=len(q) or len(q)!=len(choice):raise ValueError('Mismatched ticks')
    if np.any((choice<0)|(choice>3)):raise ValueError('Bad selector')
    factor=(choice==1).astype(float)+2.*(choice==3)
    loc=[a,b]
    probs=[p*factor[:,None],q*(choice==0)[:,None]]
    if (choice==2).any():
        if special is None:raise ValueError('No BLE specialist')
        c,r=special
        loc.append(c);probs.append(r*(choice==2)[:,None])
    return np.vstack(loc),np.column_stack(probs)
