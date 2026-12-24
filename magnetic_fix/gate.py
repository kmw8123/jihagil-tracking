"""Calendar-free and site-free comparison of a stable fix with the incumbent."""
import numpy as np
from route_transfer.online import cap
from . import check

CUTS=(.0,.1,.2,.35,.5,2.)
WIDTH=13+4*9


def features(w,base,received):
    t,v,q,point,level=[w[k] for k in ('t','v','confidence','point','floor')]
    n=len(t)
    check(base.shape==(n,3) and received.shape==(n,) and received.dtype==bool and
          np.isfinite(v).all() and np.isfinite(q).all() and np.isfinite(point).all() and
          (np.diff(t)>0.).all(),'Invalid motion or fix')
    ok=np.isfinite(base).all(1)&(level==base[:,2])
    idx=np.arange(n)
    reset=~ok|np.r_[True,(np.diff(t)>.500001)|(np.diff(t)<.499999)|~ok[:-1]|(level[1:]!=level[:-1])]
    begin=np.maximum.accumulate(np.where(reset,idx,0))
    u=v.cumsum()
    arc=abs(v).cumsum()
    b=np.where(ok,base[:,0]+1j*base[:,1],0j)
    offsets=point-u
    # At most one observation per second. No repeated use of the projected odd tick.
    k=idx[:,None]-idx[:,None]%2-2*np.arange(7)
    valid=k>=begin[:,None]
    k=k.clip(0)
    good=valid&(q[k]>=.85)
    p=offsets[k]
    votes=(abs(p[:,:,None]-p[:,None,:])<=5.)&good[:,None,:]
    weights=q[k].clip(0.)*.90**np.arange(7)
    totals=(votes*weights[:,None,:]).sum(2)
    best=(totals*good).argmax(1)
    agree=votes[idx,best]
    seen=agree.sum(1)
    use=weights*agree
    center=(p*use).sum(1)/use.sum(1).clip(.001)
    latest=np.where(agree,k,-100).max(1)
    goal=center+u
    count=received.astype(int).cumsum()
    quiet=count==np.r_[np.zeros(min(40,n),int),count[:-40]]
    permitted=ok&quiet&(idx-begin>=10)&(seen>=3)&(idx-latest<=6)&(abs(goal-b)>1.5)
    row=np.flatnonzero(permitted)
    go=goal[row]
    shift=go-b[row]
    angles=shift/abs(shift)
    off=p[row]-center[row,None]
    yes=agree[row]
    rival=(valid[row]&~yes)
    x=[abs(shift),seen[row],idx[row]-latest[row],np.minimum(60,row-begin[row]),abs(v[row]),
       (q[k[row]]*yes).sum(1)/seen[row],np.where(yes,q[k[row]],0.).max(1),
       np.where(yes,abs(off),0.).max(1),np.where(rival,q[k[row]],0.).max(1),
       (rival&good[row]).sum(1),np.where(yes,abs(off),0.).sum(1)/seen[row],
       np.where(valid[row],q[k[row]].clip(0),0.).sum(1),abs(shift).clip(0,6)]
    for lag in (2,6,14,28):
        past=np.maximum(begin[row],row-lag)
        move=u[row]-u[past]
        slip=(b[row]-b[past]-move)*angles.conj()
        dist=arc[row]-arc[past]
        x.extend([row-past,dist,abs(move),abs(b[row]-b[past]),abs(slip),slip.real,
                  abs(slip.imag),abs(go-(b[past]+move)),(move*angles.conj()).real])
    x=np.round(np.column_stack(x),5).astype('f4')
    check(x.shape==(len(row),WIDTH) and np.isfinite(x).all(),'Invalid comparison')
    return dict(x=x,row=row,target=go,base=base,begin=begin,quiet=quiet)


def utility(r):
    return .72*(r<=5.)+.18*(r<=3.)+.10*np.exp(-.5*(r/5.)**2)


def labels(w,data,y,truth):
    mark=w['t'].searchsorted(y[:,0],side='right')-1
    check((mark>=0).all() and (y[:,0]-w['t'][mark]<=.501).all(),'Clock')
    table=np.full(len(w['t']),-1)
    table[data['row']]=np.arange(len(data['row']))
    live=table[mark]
    select=(live>=0)&(data['base'][mark,2]==y[:,3])
    j=live[select]
    b=data['base'][mark[select]]
    r=abs(b[:,0]+1j*b[:,1]-truth[select])
    after=abs(data['target'][j]-truth[select])
    return data['x'][j],utility(after)-utility(r)


def screen(d,score,cut):
    base=d['base']
    take=score>cut
    target=np.full(len(base),np.nan+0j)
    target[d['row'][take]]=d['target'][take]
    out=base.copy()
    shift=0j
    prev=None
    last=0
    for i,((x,y,f),a) in enumerate(zip(base,target.tolist(),strict=True)):
        if not np.isfinite(f):
            shift=0j
            continue
        b=complex(x,y)
        if d['begin'][i]==i or not d['quiet'][i]:
            shift=0j
        desired=0j if a.real!=a.real else cap(a-b,32.)*.88
        shift+=cap(.55*(desired-shift),1.35)
        p=b+shift
        radius=1.5*(i-last)
        if prev is None or (shift==0j and prev==complex(*base[last,:2])):
            p=b
        elif abs(p-prev)>radius:
            p=prev+cap(p-prev,radius)
        out[i,:2]=p.real,p.imag
        prev=p
        last=i
    return out,int(take.sum())
