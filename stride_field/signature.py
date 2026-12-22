"""Causal observations at metre offsets rather than equally spaced times."""
import numpy as np

HORIZON=64
STEPS=14
WIDTH=STEPS+1
TOP=16


def unit(x):
    return x/np.maximum(1.e-7,np.linalg.norm(x,axis=-1,keepdims=True))


def profile(v,level,mag,valid):
    """Re-index gravity-referenced magnetic channels by actual estimated arc length."""
    n=len(v)
    if (not n or mag.shape!=(n,3) or level.shape!=(n,) or valid.shape!=(n,) or
            not np.isfinite(v).all() or not np.isfinite(mag[valid]).all()):
        raise ValueError('Invalid inertial samples')
    t=np.arange(n)
    p=np.cumsum(v)
    arc=np.cumsum(abs(v))
    j=(t[:,None]-np.arange(HORIZON)).clip(0)
    # Discrete search on an explicitly bounded history. A pause contributes no extra metres.
    distance=np.round(arc[t,None]-arc[j],6)
    want=np.arange(WIDTH)
    k=(distance[:,:,None]<want).sum(1)
    b=(t[:,None]-k).clip(0)
    a=np.minimum(t[:,None],b+1)
    start=np.maximum.accumulate(np.where(np.r_[True,level[1:]!=level[:-1]],t,0))
    left=np.round(arc[t,None]-arc[a],7)
    width=np.round(arc[a]-arc[b],7)
    alpha=((want-left)/width.clip(1.e-7)).clip(0.,1.)
    ok=(k<HORIZON)&(distance[:,-1:]>=want)&(b>=start[:,None])&np.isfinite(level[:,None])
    ok&=valid[b]&(valid[a]|(alpha>.999999))
    m=np.where(valid[:,None],mag,0.)
    field=m[a]+alpha[:,:,None]*(m[b]-m[a])
    field=np.where(ok[:,:,None],field,0.)
    offset=np.round(p[t,None]-p[a],7)+alpha*np.round(p[a]-p[b],7)
    direction=np.diff(offset,axis=1)*(ok[:,1:]&ok[:,:-1])
    direction=direction/np.maximum(.5,abs(direction))
    mean=field.sum(1)/ok.sum(1,keepdims=True).clip(1)
    centered=(field-mean[:,None])*ok[:,:,None]
    # Squash extreme disturbances but retain field shape and level as separate signals.
    shape=unit(np.tanh(centered/9.).reshape(n,-1))
    phase=np.tanh((field-[45.,-10.,30.])/[22.,32.,20.])*2.
    absolute=unit((np.concatenate((np.sin(phase),np.cos(phase)),axis=2)*ok[:,:,None]).reshape(n,-1))
    travel=unit(np.c_[direction.real,direction.imag])
    emb=np.column_stack((shape,absolute*.88,travel*.74))
    ready=ok[:,0]&(ok.sum(1)>=6)
    return dict(field=field.astype('f4'),valid=ok,course=direction.astype('c8'),
                emb=emb.astype('f4'),ready=ready,floor=level)


def pick(data,idx):
    return {k:v[idx] for k,v in data.items()}


def stack(rows):
    return {k:np.concatenate([a[k] for a in rows]) for k in rows[0]}


def search(q,bank):
    """Search only the estimated floor. Missing evidence returns an empty mask."""
    use=np.zeros((len(q['floor']),TOP),bool)
    index=np.zeros(use.shape,int)
    score=np.zeros(use.shape,'f4')
    for f in np.unique(q['floor'][q['ready']]):
        which=np.flatnonzero((bank['floor']==f)&bank['ready'])
        count=min(TOP,len(which))
        if not count:
            continue
        queries=np.flatnonzero((q['floor']==f)&q['ready'])
        ref=np.ascontiguousarray(bank['emb'][which].T,dtype=np.float64)
        for j in range(0,len(queries),96):
            ids=queries[j:j+96]
            # Quantised for the same top-k result in streaming and batched execution.
            cos=np.round(q['emb'][ids].astype(np.float64)@ref,4)
            selected=np.argpartition(-cos,count-1,axis=1)[:,:count]
            values=np.take_along_axis(cos,selected,axis=1)
            order=np.argsort(-values,axis=1,kind='stable')
            index[ids,:count]=which[np.take_along_axis(selected,order,axis=1)]
            score[ids,:count]=np.take_along_axis(values,order,axis=1)
            use[ids,:count]=True
    return index,use,score


def pair_features(q,b,ix,s,use):
    """Compare top matches with small local shifts and stride-scale errors."""
    u=q['field'][:,None]
    v=b['field'][ix]
    ok=q['valid'][:,None]&b['valid'][ix]
    angle=(q['course'][:,None]*b['course'][ix].conj()).real
    z=b['z'][ix]
    gap=abs(z[:,:,None]-z[:,None,:])
    # Only candidates with positive overlap can contribute neighbourhood support.
    overlap=ok.sum(2)
    keep=(overlap>=5)&use
    attr=[s,s-s[:,:1],overlap,b['weight'][ix],b['mirror'][ix],
          np.sum((gap<4.)&keep[:,None],axis=2),
          np.sum((gap<8.)&keep[:,None],axis=2)]
    for length in (6,WIDTH):
        a=ok[:,:,:length]
        count=a.sum(2).clip(1)
        diff=(u[:,:,:length]-v[:,:,:length])*a[:,:,:,None]
        avg=diff.sum(2)/count[:,:,None]
        residual=(diff-avg[:,:,None])*a[:,:,:,None]
        valid=a[:,:,1:]&a[:,:,:-1]
        step=np.diff(diff,axis=2)*valid[:,:,:,None]
        for y,denom in ((residual,count),(step,valid.sum(2).clip(1))):
            attr.extend(np.moveaxis(abs(y).sum(2)/denom[:,:,None],2,0))
        attr.extend(np.moveaxis(abs(avg),2,0))
        attr.extend([count,(angle[:,:,:length-1]*valid).sum(2)/valid.sum(2).clip(1)])
    # Compensate for local path registration and accumulated step-length drift.
    errors=[]
    for scale,shift in ((1.,0),(.84,0),(1.16,0),(1.,-1),(1.,1)):
        j=np.rint(np.arange(WIDTH)*scale+shift).astype(int)
        inside=(j>=0)&(j<WIDTH)
        j=j.clip(0,WIDTH-1)
        mask=q['valid'][:,None]&b['valid'][ix][:,:,j]&inside
        d=u-v[:,:,j]
        cost=np.minimum(abs(d),25.).mean(-1)
        cost=np.where(mask,cost,20.)
        errors.append(cost)
    e=np.stack(errors,axis=-1)
    weights=q['valid'][:,None,:]/q['valid'].sum(1)[:,None,None].clip(1)
    loss=(e*weights[:,:,:,None]).sum(2)
    attr.extend([loss[:,:,0],loss.min(2),(e.min(3)*weights).sum(2),loss[:,:,0]-loss.min(2)])
    result=np.stack(attr,axis=2).astype('f4')
    if not np.isfinite(result).all():
        raise ValueError('Nonfinite features')
    return result,keep


def query(q,bank):
    if not len(bank['z']):
        raise ValueError('No training survey')
    index,use,s=search(q,bank)
    x,ok=pair_features(q,bank,index,s,use)
    return bank['z'][index],ok&use,x
