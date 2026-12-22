"""Causal Wi-Fi features. BLE is excluded even from the history denominator."""
import numpy as np
from signal_match.features import history
from slot_signal.features import context,events,dictionary


def wifi_packet(a):
    return {k:x[a['kind']==0] for k,x in a.items()}


def stripped(observed):
    # The input combines a magnetic block and current and rolling radio blocks.
    x,_ = observed['combined']
    mag,ready = observed['field']
    n = mag.shape[1]
    length = (x.shape[1]-n)//2
    if length <= 6 or 2*length+n != x.shape[1]:
        raise ValueError('Invalid radio schema')
    wifi = x[:,n:n+length-6]
    on = wifi[:,-1] > 0
    mean = history(wifi,12) / np.maximum(1.,history(on[:,None].astype(float),12))
    return np.c_[mag,wifi,mean],ready | on


def split_keys(packets,keys):
    keep = dictionary([wifi_packet(a) for a in packets])
    # Verify that the same Wi-Fi sources appear in the same order in the full survey.
    np.testing.assert_array_equal(keep,keys[:len(keep)])
    return keep


def paired_context(a,t,keys,wkeys):
    entry = events(a,t,keys)
    full,ready = context(entry)
    wifi,active = context(events(wifi_packet(a),t,wkeys))
    np.testing.assert_array_equal(entry[:,:len(wkeys)],events(wifi_packet(a),t,wkeys))
    if np.any(active & ~ready):
        raise ValueError('Filtered radio introduced an observation')
    return full,ready,wifi,active


def bins(t,s):
    i = t.searchsorted(s)
    keep = (s>t[0]-.5)&(i<len(t))
    return np.bincount(i[keep],minlength=len(t))


def quality(t,a,aux,keys,active):
    """Use preceding 8 s only. Retain the original if selected Wi-Fi is unavailable."""
    if len(t)!=len(active) or not len(t):
        raise ValueError('Missing tick sequence')
    values = []
    counts = {}
    for k,name in enumerate(('WIFI','BLE4')):
        raw = bins(t,aux[name][:,0])
        mask = (a['kind']==k)
        kept = mask & np.isin(a['source'],keys)
        selected = bins(t,a['time'][kept])
        valid = bins(t,a['time'][mask])
        current = np.c_[raw,valid,selected,raw>0,selected>0]
        counts[name] = current.sum(0)
        window = history(current.astype(float),16)
        # Fraction of supported arrivals multiplied by recent acquisition frequency.
        fidelity = np.minimum(1.,window[:,2]/np.maximum(1.,window[:,0]))
        rate = window[:,3] / np.minimum(16,1+np.arange(len(t)))
        values.append((fidelity,rate))
    coverage = history(active[:,None].astype(float),16).ravel()/np.minimum(16,1+np.arange(len(t)))
    wf, _ = values[0]
    bf, br = values[1]
    weight = coverage * wf * (1.-bf*br)
    return np.where(active,np.clip(weight,0.,1.),0.), counts
