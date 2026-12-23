"""Simulate the same speed-limited blend at training and deployment."""
from collections import Counter
import numpy as np
from history_rank import estimator as est
from . import check,features as ft,trees


def step(point,base,candidate,weight,dt=1):
    delta=base+weight*(candidate-base)-point
    return point+delta*np.minimum(1.,1.5*dt/np.maximum(1.e-8,abs(delta)))


def options(a,view,previous,radio,ticks):
    feat,opt,x,valid,available=ft.evidence(a,view,radio,ticks)
    s,v=a['s'],a['v']
    good,start=est.segments(s,view,v)
    prior=est.coord(previous)
    ok=np.isfinite(prior[ticks]) & np.isfinite(prior[np.maximum(ticks-1,0)])
    row,col=np.nonzero(valid & ok[:,None])
    now=ticks[row]
    here=prior[now]
    last=prior[now-1]
    cand=opt[row,col]
    d=cand-here
    change=here-last
    delta=here-est.coord(view)[now]
    move=v[now]
    def along(z):
        return (d*z.conj()).real/np.maximum(.01,abs(z))
    rel=np.column_stack((abs(d),abs(cand-last),abs(change),abs(delta),abs(move),
                         along(change),along(delta),along(move),abs(change-move)))
    alt=ft.candidate_features(feat,x,row,col)
    x=np.column_stack((alt,rel)).astype(np.float32)
    return feat,available,good,start,row,cand,x


def train(a,view,previous,marks,truth,radio):
    k,j=ft.align(a['t'],marks[:,0],4)
    xy=est.coord(previous)
    keep=(j>=1)&np.isfinite(xy[k])&(previous[k,2]==marks[:,3])
    end=k[keep]
    now=j[keep]
    label=truth[keep]
    _,_,good,start,row,cand,x=options(a,view,previous,radio,now)
    tick=now[row]
    # A fresh intervention at this point, with the real subsequent sensor stream.
    pos=xy[tick-1].copy()
    anchor=cand.copy()
    active=np.ones(len(row),bool)
    weights=np.array([.5,1.])
    pos=np.broadcast_to(pos[:,None],(len(pos),2)).copy()
    latest=tick-1
    for t in range(9):
        n=tick+t
        base=xy[n]
        valid=np.isfinite(base)
        active &= good[n] & (n>start[n]) & valid
        if t:
            anchor+=np.where(active,a['v'][n],0j)
        pos[valid]=step(pos[valid],base[valid,None],anchor[valid,None],
                        weights*active[valid,None],(n[valid]-latest[valid])[:,None])
        latest[valid]=n[valid]
    dist=abs(label[row,None]-pos)
    control=abs(label[row]-xy[end[row]])
    delta=ft.utility(dist)-ft.utility(control)[:,None]
    w=1./np.bincount(row)[row]
    check(np.isfinite(delta).all() and np.isfinite(x).all(),'Broken action target')
    return (x,delta,w),Counter(marks=len(k),rows=len(np.unique(row)),pairs=len(row),
         opportunities=int(len(np.unique(row[(control>5.)&(dist<=5.).any(1)]))),
         failures=int(len(np.unique(row[control>5.]))))


def choices(a,view,old,radio,model,risk):
    n=len(view)
    f,available,good,start,row,cand,x=options(a,view,old,radio,np.arange(n))
    alert=trees.predict(risk['risk'],f)>=risk['cutoff']
    alert &= available
    half=trees.predict(model['half'],x)
    full=trees.predict(model['full'],x)
    def select(can_full):
        use_full=(full>half)&can_full
        values=np.where(use_full,full,half)
        best=np.full(n,-np.inf)
        np.maximum.at(best,row,values)
        idx=np.full(n,len(row),dtype=int)
        np.minimum.at(idx,row,np.where(values==best[row],np.arange(len(row)),len(row)))
        return (best,np.r_[cand,0j][idx],np.r_[np.where(use_full,1.,.5),0.][idx])
    mixed=select(True)
    return good,start,dict(selected=(alert,*mixed),half=(alert,*select(False)),
                           ungated=(available,*mixed))


def play(v,old,good,start,choice):
    alarm,value,loc,weight=choice
    allow=alarm & (value>=.05)
    stats=Counter(half=0,full=0,active=0,cancel=0)
    path=old.copy()
    latest=anchor=None
    for k,base in enumerate(est.coord(old)):
        if not good[k] or start[k]==k or not np.isfinite(base):
            stats['cancel']+=int(anchor is not None)
            anchor=None
        elif anchor is not None:
            anchor+=v[k]
        elif (k-1>start[k] and allow[k] and allow[k-1]
              and abs(loc[k-1]+v[k]-loc[k])<=3.):
            anchor=loc[k]
            ratio=weight[k]
            until=k+8
            stats['half' if ratio==.5 else 'full']+=1
        if not np.isfinite(base):
            continue
        if latest is None:
            point=base
        elif anchor is None:
            point=step(last,base,base,0.,k-latest)
        else:
            point=step(last,base,anchor,ratio,k-latest)
            stats['active']+=1
            if k>=until:
                anchor=None
        path[k,:2]=point.real,point.imag
        last,latest=point,k
    return path,stats
