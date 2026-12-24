"""Continuous display correction using only past alignment candidates."""
import numpy as np
from route_evidence.motion import follow
from route_transfer.online import cap
from yaw_anchor.motion import reverse

ARMS = ('weak_hybrid','votes','consistent','paired','remote','heading')


def target(b,v,aligned,positions,trust):
    dest = {k:b.copy() for k in ('votes','consistent','paired','remote')}
    last = None
    q = None
    weight = run = 0
    for i,row in enumerate(b):
        if not np.isfinite(row).all() or (last is not None and row[2]!=last):
            q,run,weight = None,0,0.
        last = row[2]
        if not np.isfinite(row).all():
            continue
        if q is not None:
            q += v[i]
        if not i%2:
            z = positions[i//2]
            if not np.isfinite(z):
                q,run,weight = None,0,0.
            else:
                run = run+1 if q is not None and abs(q-z)<3. else 1
                q = z
                weight = trust[i//2]
        if q is None:
            continue
        here = complex(*row[:2])
        offset = q-here
        step = cap(offset,24.)
        persistent = np.clip((run-1.)/3.,0.,1.)
        agree = np.clip((7.-abs(complex(*aligned[i,:2])-q))/4.,0.,1.)
        strong = persistent*weight
        factors = dict(votes=.72*weight,consistent=.80*strong,
                       paired=.8*strong*agree,remote=strong*np.clip((abs(offset)-4.)/4.,0.,1.))
        for name,value in factors.items():
            pos = here+value*step
            dest[name][i,:2] = pos.real,pos.imag
    return dest


def show(b,proposal):
    last = None
    prev = step = 0j
    out = b.copy()
    for i,row in enumerate(b):
        if not np.isfinite(row).all():
            continue
        current = complex(*row[:2])
        if last is None:
            prev = current
        elif i!=last+1 or b[last,2]!=row[2]:
            prev += cap(current-prev,1.5*(i-last))
            step = 0j
        else:
            drift = current-complex(*b[last,:2])
            desired = complex(*proposal[i,:2])
            correction = desired-prev-drift
            normal = min(.55,max(.05,.75*abs(drift)))
            # Smooth small shifts, but do not stick forever after a wrong lock.
            limit = normal+(.95-normal)*min(1.,max(0.,(abs(correction)-3.)/5.))
            nxt = cap(drift+cap(.42*correction,limit),1.5)
            if abs(correction)<4. and reverse(step,nxt) and not reverse(step,drift):
                nxt = cap(drift,1.5)
            step = nxt
            prev += step
        out[i,:2] = prev.real,prev.imag
        last = i
    return out


def predict(b,v,aligned,positions,trust):
    goals = target(b,v,aligned,positions,trust)
    views = {k:show(b,val) for k,val in goals.items()}
    views['heading'] = follow(b,goals['consistent'],'heading')
    return dict(weak_hybrid=b,**views)
