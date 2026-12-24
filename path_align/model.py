"""Rank directed survey matches and same-floor radio grid locations in one model."""
import numpy as np
from history_rank.estimator import coord
from radio_gate.receiver import signals
from route_transfer.online import cap
from . import check

CUTS=(0.,.02,.05,.1,.2,2.)
HOLD=2.
GROUPS={'fresh':slice(0,1),'track':slice(1,2),'center':slice(2,3),
        'grid':slice(3,11),'joint':slice(1,11)}
WIDTH=4+15+7+10+4*10+4*4


def features(t,v,base,p,info,pulse,prior,grid,rating):
    n=len(t)
    check(prior.shape==base.shape==(n,3) and p.shape==(n,3) and info.shape==(n,3,15)
          and grid.shape==rating.shape==((n+1)//2,8) and np.isfinite(v).all(),'Input shape')
    live=np.isfinite(base).all(1)
    i=np.arange(n)
    link=live[:-1]&live[1:]&(base[1:,2]==base[:-1,2])&(abs(np.diff(t)-.5)<1.e-6)
    begin=np.maximum.accumulate(np.where(np.r_[True,~link],i,0))
    z=np.where(live,coord(base),0j)
    u=np.cumsum(v)
    j=i//2
    allow=(live&(2*j>=begin)&(prior[2*j,2]==base[:,2]))[:,None]
    q=np.where(allow&np.isfinite(grid[j])&np.isfinite(rating[j]),rating[j].clip(0.,1.),0.)
    cell=np.where(q>0,grid[j]+(u-u[2*j])[:,None],np.nan+0j)
    points=np.column_stack((p,cell))
    distance=abs(points-z[:,None])
    allowed=np.isfinite(points)&live[:,None]&(distance>.2)&(distance<=26.)
    row,col=np.nonzero(allowed)
    a=points[row,col]
    here=z[row]
    step=a-here
    # Seed control refers only to the instantaneous seed, never to the beam.
    anchor=np.minimum(col,1)
    use=np.where(col<3,col,anchor)
    ma=info[row,use]
    signal=signals(t,pulse)
    features=[col==0,col==1,col==2,col>=3,ma,
            abs(step),abs(v[row]),np.minimum(80,row-begin[row]),signal['recent'][row],
            signal['count'][row],signal['age'][row],signal['trust'][row]]
    def gap(x,y):
        return np.where(np.isfinite(x)&np.isfinite(y),np.minimum(abs(x-y),40.),40.)
    ranked=np.where(col>=3,q[row,np.maximum(0,col-3)],0.)
    strong=q.max(1)
    selected=cell[i,q.argmax(1)]
    seeds=p[row,0]
    track=p[row,anchor]
    features.extend([ranked,strong[row],strong[row]-ranked,gap(a,selected[row]),
        gap(here,selected[row]),gap(a,seeds),gap(a,track),gap(here,track),
        gap(track,seeds),q[row].sum(1)])
    for lag in (2,6,12,24):
        old=np.maximum(row-lag,begin[row])
        move=u[row]-u[old]
        back=z[old]+move
        along=step*move.conj()/np.maximum(.1,abs(move))
        oldtrack=p[old,anchor]+move
        features.extend([row-old,abs(move),abs(here-z[old]),abs(here-back),abs(a-back),
                         along.real,abs(along.imag),gap(a,oldtrack),gap(here,oldtrack),gap(track,oldtrack)])
    # At most one score per past second and location. Never move cells
    # between floors when the downstream display has deferred a floor switch.
    for lag in (0,2,5,10):
        old=np.maximum(0,2*(j[row]-lag))
        valid=(j[row]>=lag)&(old>=begin[row])
        cloud=cell[old]+(u[row]-u[old])[:,None]
        for x in (a,here):
            d=gap(x[:,None],cloud)
            evidence=q[old]*np.maximum(0.,1.-(d/5.)**2)
            features.extend([np.where(valid,evidence.max(1),0.),np.where(valid,d.min(1),40.)])
    x=np.column_stack(features).astype('f4')
    check(x.shape==(len(a),WIDTH),'Invalid feature shape '+str(x.shape))
    check(np.isfinite(x).all(),'Nonfinite columns '+str(np.flatnonzero(~np.isfinite(x).all(0))))
    return dict(x=x,z=z,u=u,begin=begin,row=row,col=col,points=points,base=base)


def utility(d):
    return .65*(d<=5.)+.2*(d<=3.)+.15*np.exp(-.5*(d/4.)**2)


def labels(d,t,y,truth):
    k=t.searchsorted(y[:,0],side='right')-1
    check((k>=0).all() and (y[:,0]-t[k]<=.501).all(),'Annotation clock')
    table=np.full(d['points'].shape,-1,int)
    table[d['row'],d['col']]=np.arange(len(d['x']))
    parts=[]
    ok=d['base'][k,2]==y[:,3]
    for lag,weight in ((0,1.),(2,.7),(4,.45),(8,.2)):
        j=k-lag
        good=ok&(j>=d['begin'][k])
        rows,cols=np.nonzero(good[:,None]&(table[np.maximum(j,0)]>=0))
        ix=j[rows]
        goal=truth[rows]-(d['u'][k[rows]]-d['u'][ix])
        old=utility(abs(d['z'][ix]-goal))
        gain=utility(abs(d['points'][ix,cols]-goal))-old
        w=weight/np.maximum(1,(table[ix]>=0).sum(1))
        parts.append((d['x'][table[ix,cols]],gain,w))
    return tuple(np.concatenate(q) for q in zip(*parts,strict=True)),int(ok.sum())


def choices(d,predict):
    scores=np.full(d['points'].shape,-np.inf)
    if len(d['x']):
        scores[d['row'],d['col']]=predict(d['x'])
    out={}
    r=np.arange(len(scores))
    for k,sl in GROUPS.items():
        j=sl.start+scores[:,sl].argmax(1)
        out[k]=(d['points'][r,j],scores[r,j],j)
    return out


def display(d,v,choice,cut):
    base=d['base']
    out=base.copy()
    if cut==HOLD:
        return out,0
    p,q,_=choice
    live=q>cut
    consecutive=np.r_[False,live[:-1]&(abs(p[1:]-p[:-1]-v[1:])<=3.)]
    use=live&consecutive&(np.arange(len(v))>d['begin'])
    acc=0j
    last=None
    z=d['z']
    for i in range(len(v)):
        if i==d['begin'][i]:
            acc=0j
        if not np.isfinite(base[i,2]):
            continue
        if i>d['begin'][i]:
            change=.45*(p[i]-z[i]-acc) if use[i] else -.32*acc
            acc+=cap(change,min(.35,.42*abs(z[i]-z[i-1])))
        goal=z[i]+acc
        pos=goal if last is None else pos+cap(goal-pos,1.5*(i-last))
        last=i
        out[i,:2]=pos.real,pos.imag
    return out,int(use.sum())
