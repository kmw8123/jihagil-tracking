"""Causal time bins and rotation-tolerant features. Units m/s² and rad/s."""
import numpy as np
CH = ['accel_norm', 'vertical', 'horizontal_norm', 'gyro_norm', 'gyro_vertical',
      'gyro_horizontal_norm','accel_delta_norm','gyro_delta_norm']
def bins(timestamp_s, raw, end_s):
    """20 ms averages. The last interval ends at end_s. No interpolation."""
    t=np.asarray(timestamp_s,dtype=np.float64)
    u=np.asarray(raw,dtype=np.float64)
    ends=np.asarray(end_s,dtype=np.float64)
    if u.shape!=(len(t),6) or len(t)<2 or np.any(np.diff(t)<=0) or not np.isfinite(t).all():
        raise ValueError('Expected increasing timestamps and 6 axes')
    if np.any(ends<1):raise ValueError('First output needs a full second')
    keep=(t>=0)&(t<=ends.max())
    t=t[keep];u=u[keep]
    if not np.isfinite(u).all() or not len(t):raise ValueError('Missing IMU')
    cs=np.vstack((np.zeros((1,6)),np.cumsum(u,axis=0)))
    # Anchor each window to a local session timeline. Use only times at or before each endpoint.
    edges=ends[:,None]+np.arange(-100,1)[None,:]/50
    idx=np.searchsorted(t,edges,side='right')
    count=np.diff(idx,axis=1)
    x=np.diff(cs[idx],axis=1)/np.maximum(1,count[:,:,None])
    # Left-pad the first two seconds with the initial reading. Do not fill real gaps.
    cold=edges[:,1:]<=0
    x[cold]=u[0]
    return x.astype(np.float32),np.all((count>0)|cold,axis=1)

def norm(x):return np.sqrt(np.sum(x*x,axis=-1))

def signals(x):
    a=x[:,:,:3]
    g=x[:,:,3:]
    # A 0.4 s moving average approximates the direction of gravity in the phone frame.
    pad=np.pad(a,((0,0),(19,0),(0,0)),mode='edge')
    sums=np.pad(np.cumsum(pad,axis=1),((0,0),(1,0),(0,0)))
    axis=sums[:,20:]-sums[:,:-20]
    axis/=np.maximum(norm(axis)[:,:,None],1e-6)
    proj_a=(a*axis).sum(axis=-1)
    proj_g=(g*axis).sum(axis=-1)
    change=lambda x:norm(np.diff(x,axis=1,prepend=x[:,:1]))
    out=np.stack([norm(a)-9.80665,proj_a-9.80665,norm(a-axis*proj_a[:,:,None]),norm(g),
        proj_g,norm(g-axis*proj_g[:,:,None]),change(a),change(g)],axis=-1)
    return np.sign(out)*np.log1p(np.abs(out))

def features(s):
    # Timing and intensity features, no phone IDs, activity or mounting-position labels.
    vectors=[]
    for width in (50,100):
        x=s[:,-width:,:]
        avg=x.mean(1);sd=x.std(1)
        z=x-avg[:,None,:]
        vectors.extend([avg,sd,np.max(np.abs(x),axis=1),np.mean(np.abs(z),axis=1)])
        vectors.append(np.mean(np.abs(np.diff(x,axis=1)),axis=1))
        for lag in (5,12,18,24,31):
            vectors.append(np.mean(z[:,lag:]*z[:,:-lag],axis=1)/(sd**2+1e-3))
    return np.concatenate(vectors,axis=1).astype(np.float32)

def run_mlp(X, params):
    hidden=X
    for i,(W,b) in enumerate(params):
        hidden=hidden@W+b
        if i<len(params)-1:hidden=np.maximum(0,hidden)
    return hidden.ravel()

def run_cnn(x, params):
    hidden=x
    for i,(W,b) in enumerate(params):
        if W.ndim==3:
            windows=np.lib.stride_tricks.sliding_window_view(hidden,W.shape[0],axis=1)[:,::2]
            a=windows.transpose((0,1,3,2))
            hidden=a.reshape(a.shape[0],a.shape[1],-1)@W.reshape(-1,len(b))+b
        else:
            if hidden.ndim==3:hidden=hidden.reshape(hidden.shape[0],-1)
            hidden=hidden@W+b
        if i<len(params)-1:hidden=np.maximum(0,hidden)
    return hidden.ravel()

def predict(s,model):
    # Runtime consumes only IMU-derived channels. Model contains numeric arrays, no pickles.
    p=[]
    for m in model['members']:
        arr=lambda x:np.asarray(x,np.float32)
        pars=[(arr(W),arr(b)) for W,b in m['weights']]
        x=features(s) if m['type']=='mlp' else s
        x=np.clip((x-arr(m['mean']))/arr(m['std']),-6,6)
        y=(run_mlp if m['type']=='mlp' else run_cnn)(x,pars)
        p.append(np.clip(y,0,4))
    return np.mean(p,axis=0)
