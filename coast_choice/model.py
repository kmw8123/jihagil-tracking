"""A position proposal is determined only by samples at or before the current tick."""
import numpy as np
from route_transfer.online import cap
from history_rank.estimator import coord
from . import check

LAGS=np.array([1,2,4,8,12,20,32])
HOLD=2. # utility gain is at most one
CUTS=(.02,.05,.10,.20,HOLD)


def segments(a,old):
    t=a['t']
    v=a['v']
    check(t.shape==v.shape==(len(old),) and old.shape==a['s'].shape==(len(t),3)
          and len(t)>0 and np.isfinite(t).all() and np.all(np.diff(t)>0),'Broken clock or display')
    good=np.isfinite(old).all(1)&np.isfinite(v)&np.isfinite(a['s']).all(1)&(a['s'][:,2]==old[:,2])
    changed=(old[1:,2]!=old[:-1,2])|~good[1:]|~good[:-1]|(abs(np.diff(t)-.5)>1.e-6)
    return good,np.maximum.accumulate(np.where(np.r_[True,changed],np.arange(len(t)),0))


def candidates(a,old,ticks):
    ticks=np.asarray(ticks,int)
    check(ticks.ndim==1 and (ticks>=0).all() and (ticks<len(old)).all(),'Unknown query')
    good,start=segments(a,old)
    z=np.nan_to_num(coord(old))
    v=np.where(good,a['v'],0j)
    u=np.cumsum(v,dtype=complex)
    length=np.cumsum(abs(v),dtype=float)
    motion=np.diff(z,prepend=z[0])
    travel=np.cumsum(abs(motion))
    error=np.cumsum(abs(motion-v))
    squared=np.cumsum(abs(motion-v)**2)
    cur=z[ticks,None]
    begin=start[ticks,None]
    past=ticks[:,None]-2*LAGS
    live=(past>=begin)&good[ticks,None]
    past=np.maximum(past,begin)
    step=u[ticks,None]-u[past]
    projected=z[past]+step
    movement=cur-z[past]
    detour=step-movement
    arc=length[ticks,None]-length[past]
    progress=abs(step)/np.maximum(.01,arc)
    path=travel[ticks,None]-travel[past]
    conflict=error[ticks,None]-error[past]
    shock=squared[ticks,None]-squared[past]
    width=len(LAGS)
    cols=np.tile(np.arange(width),2)
    portion=np.repeat([.5,1.],width)
    points=cur+portion*detour[:,cols]
    valid=live[:,cols]&(abs(points-cur)>.2)&(abs(points-cur)<=32.)
    return dict(t=ticks,good=good,start=start,z=z,u=u,past=past,cols=cols,step=step,
                live=live,projected=projected,movement=movement,detour=detour,arc=arc,
                progress=progress,path=path,conflict=conflict,shock=shock,portion=portion,
                points=points,valid=valid)


def features(a,view,d):
    ticks,z,u=d['t'],d['z'],d['u']
    row,col=np.nonzero(d['valid'])
    i=ticks[row]
    lag=d['cols'][col]
    j=d['past'][row,lag]
    p=d['points'][row,col]
    here=z[i]
    motion=d['step'][row,lag]
    axis=motion/np.maximum(.05,abs(motion))
    jump=p-here
    prior=np.nan_to_num(coord(a['s']))
    grid=np.nan_to_num(coord(view))
    def global_at(k):
        return d[k][row,lag]
    def along(x):
        q=x*axis.conj()
        return [abs(x),q.real,abs(q.imag)]
    fields=[LAGS[lag],d['portion'][col],global_at('arc'),abs(motion),global_at('progress'),
            global_at('path'),global_at('conflict'),global_at('shock'),abs(global_at('movement')),
            abs(global_at('detour')),np.minimum(128,i-d['start'][i])]
    for delta in (jump,prior[i]-here,prior[i]-p,prior[j]-z[j],grid[i]-here,grid[j]-z[j]):
        fields+=along(delta)
    # Agreement of independently timed propagations; their errors can be correlated.
    for k in range(len(LAGS)):
        estimate=d['projected'][row,k]
        active=d['live'][row,k]
        fields.extend([active,np.where(active,abs(p-estimate),0.),np.where(active,abs(here-estimate),0.)])
    for t in (i,j):
        begin=d['start'][t]
        for lag0 in (2,8):
            x=np.maximum(t-lag0,begin)
            m=u[t]-u[x]
            c=z[t]-z[x]
            fields.extend([t-x,abs(m),abs(c),abs(m-c),((m-c)*jump.conj()).real/np.maximum(.1,abs(jump))])
    # Latest and earlier dispersion of the eight grid proposals. The anchor-time
    # reading is compared with the position displayed THEN, without later samples.
    check(a['z'].shape==a['score'].shape==((len(z)+1)//2,8),'Grid clock')
    for t in (i,j):
        g=t//2
        cloud=a['z'][g]+(u[t]-u[2*g])[:,None]
        w=a['score'][g]
        legal=(2*g>=d['start'][t])[:,None]&np.isfinite(cloud)&np.isfinite(w)
        w=np.where(legal,w,0.)
        cloud=np.where(legal,cloud,z[t,None])
        target=p-(u[i]-u[t])
        fields.extend([w.max(1),w.sum(1)])
        for scale in (2.,5.):
            now=(w*np.exp(-.5*(abs(cloud-z[t,None])/scale)**2)).max(1)
            alt=(w*np.exp(-.5*(abs(cloud-target[:,None])/scale)**2)).max(1)
            fields.extend([now,alt,alt-now])
    x=np.column_stack(fields).astype(np.float32)
    check(np.isfinite(x).all() and x.shape==(len(i),86),'Invalid features '+str(x.shape))
    return x,row,col


def utility(d):
    return .60*(d<=5.)+.20*(d<=3.)+.20*np.exp(-.5*(d/4.)**2)


def examples(a,view,old,marks,truth):
    ix=a['t'].searchsorted(marks[:,0],side='right')-1
    check((ix>=0).all() and (marks[:,0]-a['t'][ix]<=.501).all(),'Stale supervision')
    good,_=segments(a,old)
    ok=good[ix]&(old[ix,2]==marks[:,3])
    ticks=ix[ok]
    d=candidates(a,old,ticks)
    x,r,c=features(a,view,d)
    before=abs(d['z'][ticks]-truth[ok])
    after=abs(d['points'][r,c]-truth[ok][r])
    gain=utility(after)-utility(before[r])
    weight=1./d['valid'].sum(1)[r]
    return (x,gain,weight),dict(marks=len(ix),eligible=len(ticks),with_options=int(d['valid'].any(1).sum()),
                pairs=len(r),recoverable=int(len(np.unique(r[(before[r]>5.)&(after<=5.)]))),
                exposed=int(len(np.unique(r[(before[r]<=5.)&(after>5.)]))))


def rank(a,view,old,predict):
    d=candidates(a,old,np.arange(len(old)))
    x,r,c=features(a,view,d)
    score=np.full(d['valid'].shape,-np.inf)
    if len(x):
        score[r,c]=predict(x)
    col=score.argmax(1)
    idx=np.arange(len(old)),col
    return d['points'][idx],score[idx],col


def display(a,old,choice,threshold):
    # The incumbent stays in a separate, immutable stream. No feedback into inputs.
    if threshold==HOLD:
        return old.copy(),0
    good,begin=segments(a,old)
    point,score,_=choice
    raw=coord(old)
    out=old.copy()
    last_tick=None
    active=0
    residual=0j
    for i,base in enumerate(raw):
        if not good[i] or i==begin[i]:
            residual=0j
        elif last_tick==i-1:
            accept=(score[i]>threshold and score[i-1]>threshold and i-1>begin[i]
                    and abs(point[i-1]+a['v'][i]-point[i])<=3.)
            desired=cap(point[i]-base,32.) if accept else .85*residual
            active+=int(accept)
            bound=min(.25,max(.05,.35*abs(base-raw[i-1])))
            residual+=cap(desired-residual,bound)
        if not np.isfinite(base):
            continue
        target=base+residual
        last=target if last_tick is None else last+cap(target-last,1.5*(i-last_tick))
        out[i,:2]=last.real,last.imag
        last_tick=i
    return out,active
