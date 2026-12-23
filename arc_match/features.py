"""Causal query windows shared by calibration, scoring and candidate diagnostics."""
import numpy as np
from history_rank import estimator as est
from . import trace,check

BASE=12


def gather(atlas,a,view,old,radio,ticks):
    s,v=a['s'],a['v']
    good,start=est.segments(s,view,v)
    check(np.array_equal(view[:,2],old[:,2],equal_nan=True) and
          np.array_equal(np.isfinite(view),np.isfinite(old)),'Unsupported previous screen')
    orig,base,ok=est.evidence(s,view,v,a['z'],a['score'],radio,ticks)
    check(orig.shape[1]==BASE,'History changed')
    z=np.nan_to_num(est.coord(old))
    vel=np.where(good,v,0j)
    arc=np.cumsum(abs(vel),dtype=float)
    u=np.cumsum(vel,dtype=complex)
    offset,live,left,right,alpha=trace.behind(u,arc,start,ticks)
    past=z[left]+alpha*(z[right]-z[left])
    extrapolated=past+offset
    here=z[ticks]
    choice=np.maximum(live.sum(1)-1,0)
    forward=extrapolated[np.arange(len(ticks)),choice]
    centres=np.column_stack((here,forward,orig[:,4]))
    new,add,info,near,near_ok,depth=atlas.proposals(old[ticks,2],centres,offset,
        live&good[ticks,None],here,orig,ok)
    # Keep column zero as the incumbent of the prior candidate generator.
    points=np.column_stack((orig,new))
    flag=np.column_stack((ok,add))&(abs(points-here[:,None])>.25)
    flag &= good[ticks,None] & (ticks>start[ticks])[:,None]
    direction=offset[:,1]/np.maximum(1.,abs(offset[:,1]))
    parts=[]
    def dist(anchor):
        q=points-anchor[:,None]
        rel=q*direction[:,None].conj()
        parts.extend((abs(q),rel.real,abs(rel.imag)))
    dist(here)
    for col in (0,1,2,3,4,5,8,9,10,11):
        dist(orig[:,col])
    for k in range(len(trace.BACK)):
        dist(extrapolated[:,k])
    # Distance to past and current grid candidates, scored in the newest frame.
    ix=ticks[:,None]//2-np.arange(8)
    use=2*ix>=start[ticks,None]
    ix=ix.clip(0)
    cloud=a['z'][ix]+(u[ticks,None]-u[2*ix])[...,None]
    score=a['score'][ix]
    mask=use[:,:,None]&np.isfinite(cloud)&np.isfinite(score)
    score=np.where(mask,np.clip(score,0.,1.),0.)
    cloud=np.where(mask,cloud,here[:,None,None])
    d=abs(points[:,:,None,None]-cloud[:,None,:,:])
    for scale in (2.,5.):
        votes=(score[:,None]*np.exp(-.5*(d/scale)**2)).max(axis=3)
        incumbent=(score*np.exp(-.5*(abs(cloud-here[:,None,None])/scale)**2)).max(axis=2)
        for sl in (slice(0,1),slice(0,3),slice(3,8)):
            mean=votes[:,:,sl].mean(2)
            parts.extend((mean,mean-incumbent[:,sl].mean(1)[:,None]))
    return dict(points=points,valid=flag,near=near,near_ok=near_ok,depth=depth,
                shared=np.column_stack((base[:,0],live.sum(1),abs(orig[:,0]-here),abs(offset))),
                relative=np.stack(parts,axis=2),extra=info)


def features(data,i,j):
    # The original-only control cannot see the number, locations or scores of new candidates.
    extra=np.zeros((len(i),5))
    added=j>=BASE
    extra[added]=data['extra'][i[added],j[added]-BASE]
    x=np.column_stack((data['shared'][i],data['relative'][i,j],j,extra))
    check(np.isfinite(x).all(),'Invalid predictors')
    return x.astype(np.float32)


def utility(d):
    return .6*(d<=5.)+.2*(d<=3.)+.20*np.exp(-.5*(d/4.)**2)


def examples(atlas,a,view,old,w,radio):
    marks=w['mark'][1:]
    k=w['t'].searchsorted(marks[:,0],side='right')-1
    check((k>=0).all() and (marks[:,0]-w['t'][k]<=.501).all(),'Bad training clock')
    good,start=est.segments(a['s'],view,a['v'])
    eligible=good[k]&(old[k,2]==marks[:,3])
    ix=k[:,None]-np.array([0,2,4,8])
    r,lag=np.nonzero(eligible[:,None]&(ix>=start[k,None]))
    ticks=ix[r,lag]
    u=np.cumsum(np.where(np.isfinite(a['v']),a['v'],0j),dtype=complex)
    # Only training labels use the displacement after the decision time.
    future=w['z'][1:][r]-(u[k[r]]-u[ticks])
    data=gather(atlas,a,view,old,radio,ticks)
    value=utility(abs(data['points']-future[:,None]))-utility(abs(est.coord(old)[ticks]-future))[:,None]
    row,col=np.nonzero(data['valid'])
    x=features(data,row,col)
    weight=np.array([1.,.75,.5,.25])[lag]
    result={}
    for name,n in [('plain',BASE),('arc',BASE+trace.COUNT)]:
        take=col<n
        size=data['valid'][:,:n].sum(1).clip(1)
        result[name]=x[take],value[row[take],col[take]],(weight/size)[row[take]]
    return result,dict(marks=len(k),eligible=int(eligible.sum()),times=len(r),
                 plain=len(result['plain'][0]),arc=len(row),new=int((col>=BASE).sum()))
