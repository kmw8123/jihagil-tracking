"""All paired scores computed on post-launch checkpoints, including unavailable ones."""
from collections import Counter
import numpy as np
from paired.score import evaluate,tables
from recorder_channels.evaluate import success

CONTROL = 'wifi'
PRIMARY = 'fused'
METHODS = ('motion','mag','mag_rank','wifi','wifi_rank','floor_only',
           'inertial','map','cosine','fused')


def profile(view):
    z = view[:,0]+1j*view[:,1]
    ix = np.flatnonzero(np.isfinite(view).all(1))
    if len(ix)>1 and (abs(np.diff(z[ix]))>1.50001*np.diff(ix)).any():
        raise ValueError('Speed bound exceeded')
    r = Counter(ticks=len(z),missing=len(z)-len(ix))
    for n in (1,4):
        delta = z[n:]-z[:-n]
        u,v = delta[:-n],delta[n:]
        mask = (abs(u)>.25*n)&(abs(v)>.25*n)&((u*v.conj()).real<-.5*abs(u)*abs(v))
        r['reverse_'+str(n)] += int(mask.sum())
    return r


def grade(rows):
    # Each item contains an anonymous grouping code, times, origin, all
    # frozen displays and a complete array of official markers.
    errors = {k:[] for k in METHODS}
    counts = {k:Counter() for k in METHODS}
    groups = []
    for route, phone, t, origin, outputs, y in rows:
        if set(outputs)!=set(METHODS):
            raise ValueError('Missing comparator')
        for k in METHODS:
            view = outputs[k]
            if view.shape!=(len(t),3) or not np.array_equal(
                    np.isfinite(view), np.isfinite(outputs[CONTROL])):
                raise ValueError('Different clocks or fixes')
            counts[k].update(profile(view))
            if len(t):
                e = evaluate(t,view,y,origin)
            else:
                e = np.c_[np.full(len(y)-1,np.inf),np.zeros(len(y)-1),np.diff(y[:,3])!=0]
            errors[k].append(e)
        groups.extend((route, phone, f) for f in y[1:,3])
    values = {k:np.vstack(v) for k,v in errors.items()}
    score = {k:tables(e) for k,e in values.items()}
    labels = np.array(groups)
    masks = {}
    for i,kind in enumerate(('route','phone')):
        for name in np.unique(labels[:,i]):
            masks[kind+'_'+str(int(name))] = labels[:,i]==name
    masks['upper'] = labels[:,2]>0
    masks['ground'] = labels[:,2]==0
    masks['changed'] = values[CONTROL][:,2]==1
    masks['other'] = ~masks['changed']
    subsets = {}
    for key,mask in masks.items():
        item = dict(n=int(mask.sum()))
        for name in METHODS:
            e = values[name][mask]
            item[name] = [int(success(e,3.).sum()),int(success(e).sum()),int(e[:,1].sum())]
        subsets[key] = item
    paired = {}
    for left in (CONTROL,'map','cosine','inertial','wifi_rank'):
        paired[left] = {}
        for r in (3,5):
            base, ours = [success(values[k],r) for k in (left,PRIMARY)]
            paired[left][str(r)] = dict(gain=int((ours & ~base).sum()),loss=int((base & ~ours).sum()))
    for k,s in score.items():
        print(k,s['pass3'],s['pass5'],s['floor_count'],s['references'],s['changes_joint'],
              s['median_m'],s['p90_m'],flush=True)
    return dict(walks=len(rows),scores=score,paired=paired,groups=subsets,counts=counts)
