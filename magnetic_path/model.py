"""Build numerical descriptors independent of query labels and survey ids."""
import numpy as np
from coast_choice import model as old
from route_transfer.online import cap
from . import field,check

WIDTH=29+5+4*7+3*6+3*4
CUTS=(.02,.05,.10,.20,2.)
HOLD=2.


def inputs(atlas,a,view,base,mag,ok):
    good,begin=old.segments(a,base)
    v=a['v']
    u=np.cumsum(np.where(good,v,0j))
    z=old.coord(base)
    q=field.profile(a['t'],v,base[:,2],mag,ok&good)
    points,meta=atlas.search(q,z)
    possible=np.isfinite(points)&(abs(points-z[:,None])>.2)
    rows,cols=np.nonzero(possible)
    p=points[rows,cols]
    start=begin[rows]
    here=z[rows]
    jump=p-here
    d=abs(jump)
    control=old.coord(view)[rows]
    early=old.coord(a['s'])[rows]
    features=[meta[rows,cols],d,abs(p-control),abs(here-control),abs(early-p),abs(early-here)]
    for lag in (2,4,8,16):
        then=np.maximum(start,rows-lag)
        move=u[rows]-u[then]
        screen=here-z[then]
        transported=z[then]+move
        angle=jump*move.conj()/np.maximum(.1,abs(move))
        features.extend([rows-then,abs(move),abs(screen),abs(here-transported),
                         abs(p-transported),angle.real,abs(angle.imag)])
    for lag in (0,2,5):
        grid=rows//2-lag
        use=2*grid>=start
        grid=np.maximum(0,grid)
        recent=a['z'][grid]+(u[rows]-u[2*grid])[:,None]
        weight=np.where(use[:,None]&np.isfinite(recent)&np.isfinite(a['score'][grid]),
                        a['score'][grid],0.).astype(float)
        def support(loc):
            return np.max(np.where(weight>0,weight*np.exp(-.5*(abs(recent-loc[:,None])/4.)**2),0.),axis=1)
        one,two=support(p),support(here)
        features.extend([weight.max(1),weight.sum(1),one,two,one-two,(weight>0).sum(1)])
    for lag in (1,4,10):
        j=np.maximum(rows-lag,start)
        projection=points[j]+(u[rows]-u[j])[:,None]
        valid=(j==rows-lag)[:,None]&np.isfinite(projection)
        distance=abs(p[:,None]-projection)
        features.extend([np.min(np.where(valid,distance,99.),axis=1),
                         np.min(np.where(valid,abs(here[:,None]-projection),99.),axis=1),
                         np.sum(valid&(distance<=3.),axis=1),
                         np.min(np.where(valid&(distance<=3.),meta[j,:,19],99.),axis=1)])
    x=np.column_stack(features).astype('f4')
    check(x.shape==(len(p),WIDTH) and np.isfinite(x).all(),'Invalid descriptors '+str(x.shape))
    return dict(points=points,valid=possible,reverse=meta[:,:,21]>0,x=x,row=rows,col=cols)


def targets(data,a,base,marks,truth):
    good,begin=old.segments(a,base)
    z=old.coord(base)
    u=np.cumsum(np.where(good,a['v'],0j))
    k=a['t'].searchsorted(marks[:,0],side='right')-1
    check(np.all(k>=0) and np.all(marks[:,0]-a['t'][k]<=.501),'Timing')
    ok=good[k]&(base[k,2]==marks[:,3])
    found=np.zeros(data['valid'].shape,int)
    found[data['row'],data['col']]=np.arange(len(data['row']))
    ix=[]
    count=np.zeros(len(k))
    for lag in (0,2,4):
        parent,col=np.nonzero((ok&(k-lag>=begin[k]))[:,None]&data['valid'][np.maximum(0,k-lag)])
        np.add.at(count,parent,1)
        ix.append((parent,col,lag))
    x,y,w=[],[],[]
    for j,c,lag in ix:
        i=k[j]-lag
        x.append(data['x'][found[i,c]])
        desired=truth[j]-(u[k[j]]-u[i])
        before=abs(z[i]-desired)
        after=abs(data['points'][i,c]-desired)
        y.append(old.utility(after)-old.utility(before))
        w.append(1./count[j])
    check(abs(sum(v.sum() for v in w)-np.count_nonzero(count))<1.e-6,'Weights')
    block=tuple(map(np.concatenate,(x,y,w)))
    return block,dict(marks=len(k),eligible=int(ok.sum()),usable=int(np.count_nonzero(count)),
                      pairs=len(block[0]))


def choose(data,predict):
    score=np.full(data['valid'].shape,-np.inf)
    if len(data['row']):
        score[data['row'],data['col']]=predict(data['x'])
    col=score.argmax(1)
    idx=np.arange(len(col)),col
    return data['points'][idx],score[idx],col


def display(a,base,choice,threshold):
    """Follow a moving target, suppress isolated magnetic fixes and rapidly release."""
    if threshold==HOLD:
        return base.copy(),0
    _,begin=old.segments(a,base)
    position,gain,_=choice
    vote=gain>threshold
    stable=vote&np.r_[False,vote[:-1]]&(np.arange(len(vote))>begin)
    stable&=np.r_[False,abs(position[1:]-position[:-1]-a['v'][1:])<=3.]
    raw=old.coord(base)
    out=base.copy()
    last=None
    residual=0j
    for i,z in enumerate(raw):
        if i==begin[i]:
            residual=0j
        if not np.isfinite(z):
            continue
        if stable[i]:
            # Correct at most half of the remaining distance per update.
            residual+=cap((position[i]-z-residual)*.5,.85)
        else:
            residual*=.65
        target=z+residual
        point=target if last is None else point+cap(target-point,1.5*(i-last))
        out[i,:2]=point.real,point.imag
        last=i
    return out,int(stable.sum())
