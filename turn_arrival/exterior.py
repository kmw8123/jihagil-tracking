"""Independent exterior-map ablation after inspecting development errors."""
import numpy as np
from tracking.motion import at
from tracking.train import xy
from aihub71420.glide import cap


def locate(t,gnss,origin):
    if gnss.ndim!=2 or gnss.shape[1]!=4 or (np.diff(gnss[:,0])<0).any():
        raise ValueError('Unordered GNSS')
    rows,ok=at(gnss,t,2.5)
    z=xy(np.c_[t,rows],origin)
    return z[:,0]+1j*z[:,1],ok&(rows[:,2]>0.)&(rows[:,2]<=8.)


def measure(plan,anchors,screen,steps,gps):
    """Estimate a position from recent step transport, accepting GNSS only when corroborated."""
    z,f=anchors
    ticks=np.arange(len(screen))
    prior=screen[:,0]+1j*screen[:,1]
    v=np.cumsum(steps)
    loc,usable=gps
    # Include the unmodified prior and multiple short IMU histories.
    lag=np.array([0,4,8,12,16,20,24])
    j=(ticks[:,None]-lag).clip(0)
    p=prior[j]+(v[ticks,None]-v[j])
    center=np.median(p.real,1)+1j*np.median(p.imag,1)
    spread=np.median(abs(p-center[:,None]),axis=1)
    trust=usable&(abs(loc-center)<14.)&(plan.outside(loc)>0.)
    q=np.where(trust,.55*center+.45*loc,center)
    outside=(plan.outside(q)>0.)&((plan.outside(prior)>0.)|trust)
    gap=abs(q[:,None]-z)
    row=np.arange(len(q))
    k=gap.argmin(1)
    error=gap[row,k]
    other=np.where(f==f[k,None],np.inf,gap).min(1)
    ok=(outside&(error<=8.)&(other-error>=4.)&(spread<6.))
    # A soft map attraction, no exact snap. Continuous position persists away from references.
    weight=np.clip(1.-error/9.,0.,.6)
    target=q+weight*(z[k]-q)
    return dict(ok=ok,point=target,level=f[k],gps=trust,idx=k)


def render(s,m,policy):
    if policy not in ('floor','position','joint'):
        raise ValueError('Unknown correction')
    out=s.copy()
    pos=None
    level=None
    run=age=0
    chosen=-1
    active=np.zeros(len(s),bool)
    for i,row in enumerate(s):
        z=complex(*row[:2])
        if pos is None:
            pos=z
        if m['ok'][i]:
            run=run+1 if chosen==m['idx'][i] else 1
            chosen=m['idx'][i]
        else:
            run=0
        if run>=3:
            level=m['level'][i]
            age=0
            if policy!='floor':
                z=m['point'][i]
            active[i]=True
        if age>=6:
            level=None
        if level is not None and policy!='position':
            out[i,2]=level
        age+=1
        pos+=cap(z-pos,1.5)
        out[i,:2]=pos.real,pos.imag
    return out,active


def replays(plan,anchors,screen,steps,gps):
    m=measure(plan,anchors,screen,steps,gps)
    no=measure(plan,anchors,screen,steps,(gps[0],np.zeros(len(screen),bool)))
    views={'baseline':screen}
    for key in ('floor','position','joint'):
        views[key],active=render(screen,m,key)
    views['without_gps']=render(screen,no,'joint')[0]
    return views,active,m['gps']
