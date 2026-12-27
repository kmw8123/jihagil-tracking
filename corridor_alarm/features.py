"""Features computed at run time, without landmarks or future observations."""
import numpy as np
from graph_walker.pace import wrap
from graph_walker.dev import previous
from map_filter.evaluate import require

LOCAL=18
BINS=(4,16,40)
WIDTH=LOCAL+len(BINS)*12


def sums(a,n):
    cs=np.r_[0.,np.cumsum(a,dtype=float)]
    j=np.arange(len(a))+1
    return cs[j]-cs[np.maximum(0,j-n)]


def means(a,n):
    return sums(a,n)/np.minimum(np.arange(len(a))+1,n)


def describe(paths,record,values,v):
    frames,base,_=record
    t,raw,yaw,ok,_=values
    require(len(t)==len(frames)==len(v)==len(base)-1 and np.allclose(np.diff(t),.25),'Bad cadence')
    local=np.zeros((len(t),LOCAL))
    xy=np.stack([paths.position(*p) for p in base])
    dx=np.diff(xy,axis=0)
    ds=np.linalg.norm(dx,axis=1)
    safe=np.where(ok,yaw,0.)
    sensor=v[:,None]*.25*np.column_stack([np.cos(safe),np.sin(safe)])
    deviation=np.linalg.norm(sensor-dx,axis=1)
    turn=np.where(ok & np.r_[False,ok[:-1]],np.abs(wrap(np.diff(safe,prepend=safe[0]))),0.)
    lag=np.linalg.norm(np.stack([paths.position(*q.base) for q in frames])-xy[1:],axis=1)
    local[:,:9]=np.column_stack([ok,v,ds,deviation,turn,lag,raw[:,0],raw[:,16],raw[:,19]])
    for i,q in enumerate(frames):
        if not len(q.rivals):
            continue
        x=q.features
        # 11 values for the current candidate, 11 for each alternative, 6 relative.
        local[i,9:]=[x[0,1],abs(x[0,2]),x[0,3],x[0,7],x[0,9],x[0,10],
                    x[0,24],x[:,25].max(),x[:,18].max()]
    columns=[local]
    for n in BINS:
        along=np.hypot(sums(dx[:,0]-sensor[:,0],n),sums(dx[:,1]-sensor[:,1],n))
        avg=means(v,n)
        columns.append(np.column_stack([sums(ds-v*.25,n),along,sums(deviation,n),
                  sums(turn,n),means(lag,n),means(lag>.75,n),means(v<=0,n),avg,
                  np.sqrt(np.maximum(0.,means(v*v,n)-avg**2)),means(local[:,12],n),
                  means(local[:,14],n),means(local[:,16],n)]))
    x=np.column_stack(columns)
    require(x.shape==(len(t),WIDTH) and np.isfinite(x).all(),'Features')
    return x


def cases(t,valid,truth,steps):
    use=truth.use
    j=previous(t,truth.time[use])
    i=j-steps+1
    fresh=(j>=0)&(truth.time[use]-t[j]<.25+1.e-9)
    return i,j,fresh&(i>=0)&valid[np.maximum(i,0)]


def targets(paths,record,values,truth,steps):
    frames,base,_=record
    t,_,_,ok,_=values
    i,j,good=cases(t,ok,truth,steps)
    endpoint=np.stack([paths.position(*base[k+1]) for k in j])
    error=np.linalg.norm(endpoint-truth.points[truth.use],axis=1)
    bad=~((error<=5)&(j>=0)&ok[j]&(truth.time[truth.use]-t[j]<.25+1.e-9))
    return i[good],bad[good].astype(int)


def expanded(x,extra):
    return np.column_stack([x,np.broadcast_to(extra,(len(x),WIDTH))])
