"""GPS comparison using station geometry for live-recorded Android sessions, offline only."""
import numpy as np
from magnetic_visits import field as local,locate,smooth
from . import phone
from .live import LiveBlend

KEYS=('raw_gps','raw_off','gps','off','conservative','conservative_turn')


def enforce(path,t,start,p):
    """Continue the motion cap across orientation gaps, leaving missing estimates missing."""
    view=path.copy()
    last=start
    for i,target in enumerate(phone.xy(path)):
        if not np.isfinite(target):
            continue
        step=target-p
        if t[i]<=last:
            raise ValueError('Clock order')
        p+=step*min(1.,3.*(t[i]-last)/max(1.e-9,abs(step)))
        view[i,:2]=p.real,p.imag
        last=t[i]
    return view


def track(raw,start,geo,atlas,weights):
    inputs=local.motion(raw,start,geo)
    if inputs is None:
        return np.array([start[0]]),{k:np.full((1,3),np.nan) for k in KEYS},0
    d,w=inputs
    t=d['t']
    def prior(obs):
        x=local.particles(obs,geo,conf=.4,learned=False)
        return local.stable(x,t,start[0],d['ref'])
    gps=prior(d)
    off=prior(dict(d,gps=np.full_like(d['gps'],np.nan)))
    if not np.array_equal(gps[:,2],off[:,2],equal_nan=True):
        raise ValueError('Different floor hypotheses')
    # If there is no usable orientation, keep each branch's raw estimate.
    # No magnetic evidence means zero GPS weight in the conservative comparison.
    paths={k:(gps if k in ('raw_gps','gps') else off).copy() for k in KEYS}
    valid=np.isfinite(gps).all(1)&np.isfinite(off).all(1)&np.isfinite(w['f'])
    runs=np.flatnonzero(np.diff(np.r_[False,valid,False])).reshape(-1,2)
    for begin,end in runs:
        sl=slice(begin,end)
        packet={k:x[sl] for k,x in w.items()}
        v=packet['v']
        if packet['valid'].any():
            r=locate.positions(packet,v,packet['f'],atlas,weights)
        else:
            shape=(len(v),1)
            r=dict(z=np.zeros(shape,complex),multi=np.zeros(shape),
                   valid=np.zeros(shape,bool),radio=np.zeros(len(v),bool))
        if r['radio'].any():
            raise ValueError('Unexpected receiver data')
        g,o=gps[sl],off[sl]
        # Each restart has its own pair of particle states. They can already
        # be far apart, so reset trust, not the particle locations.
        _,a=phone.votes(g,o,v,r)
        for key,x in [('gps',g),('off',o)]:
            paths[key][sl]=smooth.adjust(x,v,a,brake=True,damp=False)
        live=LiveBlend()
        for i,(gp,op) in enumerate(zip(phone.xy(g),phone.xy(o),strict=True)):
            visit=(a[0][i],a[1][i]) if a[1][i]>0. else None
            pos=live.update(gp,op,o[i,2],v[i],visit)
            paths['conservative'][begin+i,:2]=live.magnetic.real,live.magnetic.imag
            paths['conservative_turn'][begin+i,:2]=pos.real,pos.imag
    out={k:enforce(x,t,start[0],d['ref']) for k,x in paths.items()}
    return t,out,int(w['valid'].sum())
