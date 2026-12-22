"""Bounded-memory motion compensation of competing clusters on the current level."""
import numpy as np
from recovery.beam import raster
from heading_drift.arbiter import infer
from heading_drift.stable import stable
from signal_match.align import votes

LAG = np.array([0,4,8,12,16,24,32,40,48,60])
NAMES = ('motion','short','local','peak','recent','second','half')
WINDOW = int(max(LAG))+1


def atlas(g):
    grid,origin = raster(g)
    return grid,origin,g['levels']


def map_gap(index,level,z):
    grid,origin,levels = index
    r = np.searchsorted(levels,level)
    r = np.clip(r,0,len(levels)-1)
    p = z-origin
    x = np.rint(p.real)
    y = np.rint(p.imag)
    i = x.clip(0,grid.shape[1]-1).astype(int)
    j = y.clip(0,grid.shape[2]-1).astype(int)
    gap = grid[r,i,j]+np.hypot(x-i,y-j)
    return np.where(levels[r]==level,gap.clip(0.,40.),40.)


def signals(path,steps,centres,p):
    if p.shape!=(len(path),len(centres)) or len(path)!=len(steps) or not len(centres):
        raise ValueError('Invalid observations')
    if not np.isfinite(steps).all() or not np.isfinite(p).all():raise ValueError('Nonfinite measurements')
    level = path[:,2]
    valid = np.isfinite(path).all(1)
    z = np.where(valid,path[:,0]+1j*path[:,1],0j)
    reset = ~valid | np.r_[True,(level[1:]!=level[:-1])|~valid[:-1]]
    start = np.maximum.accumulate(np.where(reset,np.arange(len(path)),0))
    q = p*(level[:,None]==centres[:,2])*valid[:,None]
    k = min(3,len(centres))
    # Use stable sorting so the result is independent of other frames.
    ix = np.argsort(-q,axis=1,kind='stable')[:,:k]
    cx = (centres[:,0]+1j*centres[:,1])[ix]
    mass = np.take_along_axis(q,ix,axis=1)
    changed = np.r_[True,np.max(abs(np.diff(q,axis=0)),axis=1)>1.e-7]
    stamp = np.maximum.accumulate(np.where(changed|reset,np.arange(len(path)),0))
    dx,trust = votes(path,steps,centres,p)
    return dict(level=level,ok=valid,base=z,reset=start,pos=cx,mass=mass,stamp=stamp,
                cum=np.cumsum(steps),distance=np.cumsum(abs(steps)),peak=q.max(1),
                sum=q.sum(1),gini=(q*q).sum(1),legacy=dx*trust,confidence=trust)


def block(s,index,i):
    # At each frame carry several past hypotheses to 'now', using only measured movement.
    base = s['base'][i]
    n = len(i)
    row = np.arange(n)
    j = i[:,None]-LAG
    active = j>=s['reset'][i,None]
    j = j.clip(0)
    fresh = s['stamp'][j]
    active[:,1:] &= fresh[:,1:]!=fresh[:,:-1]
    move = s['cum'][i,None]-s['cum'][j]
    walk = s['distance'][i,None]-s['distance'][j]
    loc = s['pos'][j]+move[:,:,None]
    weight = s['mass'][j]*active[:,:,None]
    # Larger uncertainty for a longer dead-reckoned displacement.
    sigma = 3.2+.18*walk
    temporal = np.exp(-LAG/40.)
    def support(x):
        z = abs(x[:,:,None,None]-loc[:,None])
        return (np.exp(-.5*(z/sigma[:,None,:,None])**2)*weight[:,None]).sum(-1)
    seeds = np.column_stack([base,loc.reshape(n,-1)])
    mass = support(seeds)
    recent = mass[:,:,:5].sum(-1)
    long = (mass*temporal).sum(-1)
    prior = .18+.82/(1.+(abs(seeds-base[:,None])/9.)**2)
    near = np.argmax(prior*long,axis=1)
    first = np.argmax(long,axis=1)
    far = abs(seeds-seeds[row,first,None])>7.
    other = np.argmax(far*long,axis=1)
    peak = np.argmax(recent,axis=1)
    def centre(id,short=False):
        x = seeds[row,id]
        w = weight*(temporal*(LAG<=16 if short else 1))[None,:,None]
        dist = abs(x[:,None,None]-loc)/sigma[:,:,None]
        w = w*np.exp(-.5*dist**2)
        total = w.sum((1,2))
        mean = (w*loc).sum((1,2))/np.maximum(1.e-10,total)
        return np.where(total>1.e-6,mean,base)
    anchors = np.column_stack([base,base+s['legacy'][i],centre(near),centre(first),
                               centre(peak,True),centre(other)])
    anchors = np.column_stack([anchors,.5*(base+anchors[:,2])])
    strength = support(anchors)
    r = abs(anchors-base[:,None])
    # Do not let a lone distant match win. Also require a recent observation.
    agree = (strength>.035).sum(-1)
    usable = (agree>=2)&(strength[:,:,:4].max(2)>.035)&((r<=10.)|(agree>=3))
    usable[:,0] = True
    anchors = np.where(usable,anchors,base[:,None])
    strength = support(anchors)
    r = abs(anchors-base[:,None])
    back = anchors[:,:,None]-move[:,None,:]
    level = s['level'][i,None,None]
    gap = map_gap(index,level,back)
    live = j>=s['reset'][i,None]
    profile = [s[k][i] for k in ('peak','sum','gini','confidence')]
    profile.extend([np.minimum(35.,.5*(i-s['reset'][i])),abs(s['legacy'][i]),
                    mass[row,first].sum(1),long[row,other],abs(anchors[:,3]-anchors[:,2])])
    static = []
    for w in (5,len(LAG)):
        h = live[:,:w]
        length = h.sum(1).clip(1)
        error = abs(base[:,None]-s['base'][j[:,:w]]-move[:,:w])
        profile.extend([(walk[:,:w]*h).max(1),(error*h).sum(1)/length,
                        (weight[:,:w,:].sum(2)>0.).sum(1)])
        mag = strength[:,:,:w]
        g = gap[:,:,:w]
        static.extend([mag.sum(2),mag.max(2),(mag>.035).sum(2),
                       (g*h[:,None,:]).sum(2)/length[:,None],
                       ((g<=2.)*h[:,None,:]).sum(2)/length[:,None],
                       ((g>=7.)*h[:,None,:]).sum(2)/length[:,None]])
    static.extend([r,gap[:,:,0],strength[:,:,0],abs(anchors-anchors[:,1,None]),
                   abs(anchors-anchors[:,2,None]),abs(anchors-anchors[:,3,None])])
    z = np.stack(static,axis=2)
    x = np.concatenate([np.broadcast_to(np.column_stack(profile)[:,None,:],
            (n,len(NAMES),len(profile))),z,z-z[:,0:1]],axis=2)
    return anchors,x.astype('f4')


def candidates(d,points,p,index,chosen=None):
    s = signals(d['prior'],d['v'],points,p)
    if chosen is None:chosen = np.arange(len(p))
    parts = [block(s,index,chosen[a:a+128]) for a in range(0,len(chosen),128)]
    return tuple(np.concatenate(z) for z in zip(*parts))


def learn_scores(x,w):
    return np.vstack([infer(chunk.reshape(-1,chunk.shape[-1]),w).reshape(chunk.shape[:2])
                      for chunk in np.array_split(x,max(1,len(x)//256))])


def shown(d,z):
    p = d['prior'].copy()
    valid = np.isfinite(p).all(1)
    p[valid,:2] = np.c_[z.real,z.imag][valid]
    return stable(p,d['t'],d['start'][0],d['ref'].item())


def choose(anchors,scores):
    ix = np.argmax(scores,axis=1)
    row = np.arange(len(scores))
    centre = anchors[row,ix]
    # Average only hypotheses in the same neighbourhood as the winner.
    w = np.exp((scores-scores.max(1)[:,None])/.11)
    w *= abs(centre[:,None]-anchors)<6.
    avg = (anchors*w).sum(1)/w.sum(1)
    return dict(best=centre,cluster=avg)
