"""Location proposals in metres, using only the display and motion up to the current tick."""
import numpy as np

LAGS=np.array([0,2,4,8,12,18,24,32])
TRAIL=np.arange(0,18,2)
N_INERTIAL=len(LAGS)+1


def history(screen,v,t):
    if screen.shape!=(len(v),3) or np.any(t<0) or np.any(t>=len(v)) or not np.isfinite(v).all():
        raise ValueError('Invalid motion or index')
    ok=np.isfinite(screen).all(1)
    same=ok[1:]&ok[:-1]&(screen[1:,2]==screen[:-1,2])
    start=np.maximum.accumulate(np.where(np.r_[True,~same],np.arange(len(v)),0))
    pos=np.where(ok,screen[:,0]+1j*screen[:,1],0j)
    a=np.maximum(t[:,None]-LAGS,start[t,None])
    b=np.maximum(t[:,None]-TRAIL,start[t,None])
    d=np.cumsum(v)
    vel=d[t,None]-d[a]
    z=pos[a]+vel
    # Median of candidate offsets resists a large single-frame radio jump.
    med=np.median(z.real,1)+1j*np.median(z.imag,1)
    return dict(z=np.c_[z,med],base=pos[t],hops=pos[t,None]-pos[a],v=vel,
                age=t-start[t],trail=d[t,None]-d[b],screen=pos[t,None]-pos[b],
                reach=np.cumsum(abs(v))[t,None]-np.cumsum(abs(v))[a],
                ok=ok[t]&(t>start[t]))


def length(x,r):
    return x*(r/np.maximum(abs(x),r))


def offsets(layer,z):
    raw,seen,_,valid=layer.at(z)
    x=raw-z
    y=seen-z
    # Never prefer a far training component to a nearby unobserved part of the map.
    use=valid&(abs(y)<4.)&(abs(y)-abs(x)<2.)
    return x,y,np.where(use,y,np.where(abs(x)<4.,x,0j)),valid


def layout(layer,q,h):
    shape=q.shape
    values=[]
    for key in ('trail','screen'):
        path=q[:,:,None]-h[key][:,None,:]
        raw,seen,mark,valid=layer.at(path)
        nearest=np.where(valid,abs(raw-path),8.).clip(0.,8.)
        close=np.where(valid,abs(seen-path),12.).clip(0.,12.)
        switch=(mark[:,:,1:]!=mark[:,:,:-1])&(mark[:,:,1:]>0)&(mark[:,:,:-1]>0)
        sub=[]
        for dist in (nearest,close):
            sub.extend((dist[:,:,0],dist.mean(2),dist.max(2),
                        (dist>.7).mean(2),(dist>2.).mean(2)))
        sub.extend((switch.mean(2),((mark==0)&valid).mean(2)))
        for a in sub:
            values.extend((a,np.broadcast_to(a[:,0:1],shape),a-a[:,0:1]))
    return values


def build(layer,screen,v,t):
    h=history(screen,v,t)
    u=h['z']
    base=h['base']
    x,y,toward,valid=offsets(layer,u)
    seed=u[:,[0,3,5,8]]
    move=toward[:,[0,3,5,8]]
    poses=np.c_[u,seed+.7*move,base+.5*length(x[:,0],3.)]
    # Do not follow a correction farther than a short walk.
    delta=length(poses-base[:,None],6.)
    poses=base[:,None]+delta
    allowed=(h['ok']&valid[:,0]&(abs(x[:,0])<=4.))
    data=[abs(delta),np.broadcast_to(h['age'].clip(0,32)[:,None],poses.shape)]
    for j in (2,3,4,5,6,7):
        move=h['v'][:,j,None]
        hop=h['hops'][:,j,None]
        disagreement=move-hop
        norm=delta/(abs(delta)+.05)
        for a in (abs(move),abs(hop),abs(disagreement),h['reach'][:,j,None],
                  abs(disagreement-delta),(move*norm.conj()).real,(hop*norm.conj()).real):
            data.append(np.broadcast_to(a,poses.shape))
    dist=abs(poses[:,:,None]-u[:,None,:])
    data.extend((dist.mean(2),dist.max(2),(dist<=1.5).mean(2),(dist<=4.).mean(2)))
    n=len(data)
    data.extend(layout(layer,poses,h))
    features=np.stack(data,axis=-1).astype('f4')
    if not np.isfinite(features).all():
        raise ValueError('Invalid feature')
    return poses,features,n,allowed,toward[:,0]


def batches(layers,screen,v,t):
    for f,layer in layers.items():
        idx=np.flatnonzero(screen[t,2]==f)
        if len(idx):
            yield idx,build(layer,screen,v,t[idx])


def utility(error):
    return (error<=5.).astype(float)+.3*(error<=3.)-.025*np.minimum(error,10.)


def actions(model,features,poses):
    values=model.predict(features.reshape(-1,features.shape[2])).reshape(poses.shape)
    # Recenter the gain at the no-move candidate. Prefer a small change on ties.
    step=poses-poses[:,0:1]
    value=values-values[:,:1]-.012*abs(step)
    choice=value.argmax(1)
    i=np.arange(len(poses))
    return step[i,choice],value[i,choice]
