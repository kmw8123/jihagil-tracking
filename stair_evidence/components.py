"""Feature extraction at the last sample in each half-second, without sensor placement IDs."""
import numpy as np
from lift_walk import stairs
from .vectors import require,review,raw,digest,HERE

def project(x):
    require(x.ndim==3 and x.shape[1:]==(2,3) and np.isfinite(x).all(),'Six channels')
    if len(x)<160:return np.empty((0,90),np.float32)
    # Window of vectors, not scalars. No sample later than the tick enters this view.
    v=np.lib.stride_tricks.sliding_window_view(x.astype(np.float64),160,axis=0)[::40]
    a,g=v[:,0],v[:,1]
    def unit(x):
        return x/np.maximum(1.e-6,np.linalg.norm(x,axis=1,keepdims=True))
    vertical=unit(a.mean(2))
    def parts(s):
        up=np.einsum('bik,bi->bk',s,vertical)
        side=np.linalg.norm(s-vertical[:,:,None]*up[:,None,:],axis=1)
        return up,side
    u,h=parts(a)
    turn,tilt=parts(g)
    def summarize(s):
        dx=np.diff(s)
        d=s-s.mean(1,keepdims=True)
        var=np.mean(d*d,1)+1.e-7
        q=[s.mean(1),s.std(1),s.min(1),s.max(1),
           np.mean(np.abs(dx),1),dx.std(1),
           np.mean(d*d*d,1)/var**1.5,np.mean(d**4,1)/var**2,
           np.mean(s[:,120:],1)-np.mean(s[:,:40],1),
           np.std(s[:,120:],1)-np.std(s[:,:40],1)]
        for lag in (8,16,24,32,40,48,64):
            q.append(np.mean(d[:,lag:]*d[:,:-lag],1)/var)
        return q
    def corr(x,y):
        return np.mean((x-x.mean(1,keepdims=True))*(y-y.mean(1,keepdims=True)),1)/(x.std(1)*y.std(1)+1.e-6)
    hints=[]
    for s in (u,h,turn,tilt):hints+=summarize(s)
    for left,right in ((u,h),(turn,tilt),(u,tilt),(h,tilt),(u,turn),(h,turn)):
        hints.extend([corr(left,right),corr(left[:,12:],right[:,:-12]),corr(right[:,12:],left[:,:-12])])
    block=unit(a.reshape(len(a),3,4,40).mean(3))
    drift=np.linalg.norm(np.diff(block,axis=2),axis=1)
    hints.extend([drift[:,k] for k in range(3)])
    hints.append(np.linalg.norm(block[:,:,3]-block[:,:,0],axis=1))
    out=np.column_stack(hints).astype('f4')
    require(out.shape==(len(v),90) and np.isfinite(out).all(),'Vector projection')
    return out

def features(norm,xyz):
    ticks,b=stairs.features(norm)
    return ticks,np.concatenate([b,project(xyz)],axis=1)

def inputs(rows,axes,part,h):
    require(part in ('train','validation'),'Unknown split')
    token=review.stamp(HERE/'components.py')+review.stamp(raw.HERE/'stairs.py')+h
    path=raw.CACHE/('stair-proj-'+part+'-'+token[:12]+'-'+h[:12]+'.npz')
    if not path.exists():
        chunks=[]
        for (_,s,y),vectors in zip(rows,axes,strict=True):
            for k in range(4):chunks.append(features(s[:,k],vectors[:,k])[1])
        f=np.vstack(chunks)
        with path.open('xb') as stream:
            np.savez(stream,version=np.array(token),features=f,signature=np.array(digest(f)))
    with np.load(path,allow_pickle=False) as z:
        inputs=z['features']
        require(str(z['version'])==token and str(z['signature'])==digest(inputs),'Feature cache')
    table=[];at=0
    for (w,s,y),v in zip(rows,axes,strict=True):
        ticks=np.arange(159,len(s),40)
        for k in range(4):
            values=inputs[at:at+len(ticks)]
            at+=len(ticks)
            for j in (0,len(ticks)//2,len(ticks)-1):
                i=ticks[j]+1
                _,r=features(s[i-160:i,k],v[i-160:i,k])
                np.testing.assert_allclose(r[0],values[j],rtol=1e-4,atol=1e-5)
            table.append((w,k,values,y,ticks))
    require(at==len(inputs),'No tail rows')
    return table,digest(inputs)
