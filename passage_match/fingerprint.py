"""Query a training-only magnetic, walking and radio survey with trailing sensor windows."""
import numpy as np
from signal_path.survey import unit,encode

# The classifier uses the same ordered fingerprint for reference and live observations.
TOP=24
HISTORY=24
LAGS=np.array([0,4,10,18])
WINDOW=HISTORY+int(LAGS[-1])


def mean(x,valid,a,b):
    """Trailing [a,b) ticks. Keep missing scans out of the denominator."""
    j=np.arange(1,len(x)+1)
    def window(z):
        c=np.vstack([np.zeros((1,z.shape[1])),np.cumsum(z,axis=0,dtype=float)])
        return c[(j-a).clip(0)]-c[(j-b).clip(0)]
    n=window(valid[:,None])
    return window(x*valid[:,None])/n.clip(1.),n[:,0]>0


def series(v,field,mag,packet):
    if (v.ndim!=1 or field.shape!=(len(v),3) or mag.shape!=v.shape or packet.ndim!=2 or
        len(packet)!=len(v) or not np.isfinite(v).all() or not np.isfinite(field).all()):
        raise ValueError('Inconsistent observation clock')
    wifi,on=encode(packet)
    fast,_=mean(wifi,on,0,6)
    slow,_=mean(wifi,on,4,18)
    radio=unit(np.c_[unit(fast),.7*unit(slow)])
    direction=np.c_[v.real,v.imag]
    mag_abs=[];mag_shape=[];move=[]
    center,ok=mean(field,mag,0,16)
    for a,b in ((0,2),(2,4),(4,7),(7,11),(11,16),(16,24)):
        vel,_=mean(direction,np.ones(len(v),bool),a,b)
        move.append(vel/(.25+np.linalg.norm(vel,axis=1,keepdims=True)))
        f,seen=mean(field,mag,a,b)
        # Smooth bounded difference through two phase channels, insensitive to outliers.
        f0=np.tanh((f-[45.,-10.,30.])/[22.,32.,20.])*2.
        mag_abs.append(np.c_[np.cos(f0),np.sin(f0)]*seen[:,None])
        diff=np.tanh((f-center)/10.)
        mag_shape.append(diff*(seen&ok)[:,None])
    result=dict(r=radio,m=unit(np.hstack(mag_abs)),h=unit(np.hstack(mag_shape)),
                v=unit(np.hstack(move)))
    return {k:v.astype('f4') for k,v in result.items()}


def query(survey,x,level):
    """Return separate feature matches for the top joint exemplars. No time or label input."""
    n=len(level)
    ok=np.zeros((n,TOP),bool)
    z=np.zeros((n,TOP),complex)
    desc=np.zeros((n,TOP,6),'f4')
    for f in np.unique(level[np.isfinite(level)]):
        where=np.flatnonzero(survey['floor']==f)
        if not len(where):continue
        indices=np.flatnonzero(level==f)
        idx={k:np.ascontiguousarray(survey[k][where]) for k in x}
        k=min(TOP,len(where))
        for batch in range(0,len(indices),128):
            i=indices[batch:batch+128]
            parts=[x[key][i]@idx[key].T for key in ('m','h','v')]
            if x['r'][i].any():radio=x['r'][i]@idx['r'].T
            else:radio=np.zeros_like(parts[0])
            # A missing reference modality cannot earn a high score by matching zeros.
            value=2.*parts[0]+.7*parts[1]+parts[2]+4.*radio
            active=(np.linalg.norm(x['m'][i],axis=1)+np.linalg.norm(x['r'][i],axis=1))>0.
            pick=np.argpartition(-value,k-1,axis=1)[:,:k]
            ix=np.arange(len(i))[:,None]
            pick=pick[ix,np.argsort(-value[ix,pick],axis=1,kind='stable')]
            selected=where[pick]
            z[i,:k]=survey['z'][selected]
            ok[i,:k]=active[:,None]
            desc[i,:k]=np.stack([a[ix,pick] for a in (*parts,radio,value)]+[survey['w'][selected]],2)
    return dict(z=z,mask=ok,features=desc)


def features(answers,ticks,level,v,prior):
    """Check each retrieved position against independent matches before this tick."""
    if not len(ticks) or (ticks<0).any() or (ticks>=len(v)).any():raise ValueError('Bad query')
    starts=np.maximum.accumulate(np.where(np.r_[True,level[1:]!=level[:-1]],np.arange(len(v)),0))
    j=ticks[:,None]-LAGS
    valid=j>=starts[ticks,None]
    j=np.maximum(j,0)
    z=answers['z'][ticks]
    mask=answers['mask'][ticks]
    a=answers['features']
    attr=a[ticks]
    cov=answers['mask'][j]&valid[:,:,None]
    delta=np.cumsum(v)
    shifted=answers['z'][j]+(delta[ticks,None]-delta[j])[:,:,None]
    d=abs(z[:,:,None,None]-shifted[:,None])
    high=a[j,:,4]
    likelihood=np.exp(6.*(high-high[:,:,:1]))*cov
    likelihood/=likelihood.sum(2,keepdims=True).clip(1.e-7)
    prior_distance=abs(z-prior[ticks,None])
    columns=[attr,attr-attr[:,:1],np.log1p(prior_distance)[:,:,None]]
    for radius in (2.5,6.):
        k=np.exp(-.5*(d/radius)**2)
        columns.extend([(k*likelihood[:,None]).sum(3),(k*cov[:,None]).mean(3)])
    return z,mask,np.where(mask[:,:,None],np.concatenate(columns,2),0.).astype('f4')
