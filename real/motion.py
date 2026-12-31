"""Five motion regressors and four/eight-fold corridor directions."""
import numpy as np
from .kinematic import diff, sm, limit, display

def norm(u,floor=.01):return u/np.maximum(abs(u),floor)
def innovation(a,trajectory):
    # Accumulated relative displacement is less affected by constant GNSS offset.
    pos=np.r_[0j,a['z']];ix=np.r_[0,a['index']];ns=len(pos)
    sigma=np.r_[0.,a['acc']]
    hold=np.searchsorted(ix,np.arange(len(trajectory)),side='right')-1
    pred=trajectory[ix]
    reg=[]
    for horizon in (18,56,144):
        start=np.minimum(np.arange(ns),np.searchsorted(ix,np.maximum(0,ix-horizon)))
        dp=pred-pred[start];dz=pos-pos[start]
        noise=np.clip(.35*(sigma+sigma[start]),2.,34.)
        weight=(np.minimum(abs(dp),abs(dz))/(noise+4.))**2
        weight=np.minimum(1.,weight)*np.minimum(1.,horizon/np.maximum(1.,ix-ix[start]))
        cross=norm(dz)*norm(dp.conj())
        err=abs(dp-dz)/(noise+2.5)
        weight*=1./(1.+.16*err**2)
        for r in (.13,.034):
            denom=.18+sm(weight,r)
            sine=sm(weight*cross.imag,r)/denom
            scale=sm(weight*np.clip(np.log((abs(dz)+1.)/(abs(dp)+1.)),-.5,.5),r)/denom
            reg.append((sine[hold],scale[hold]))
    return reg
def basis(a):
    p=a['p'];d=diff(p);v=abs(d);go=v>.015
    local=np.exp(1j*a['local'])
    context=a['context'];stairs=context[:,1]+context[:,2];still=context[:,3]
    spin=sm(np.minimum(abs(a['spin']),1.),.16);off=sm(1.-np.minimum(abs(a['phase']),1.),.08)
    cols=[];names=[]
    def add(name,col):
        names.append(name);cols.append(col)
    add('stride',d)
    add('heading',1j*d)
    for k,x in [('slow',1.-np.clip(1.84*v,.0,1.)),('brisk',np.clip(2.*v-1.12,.0,.8)),
       ('raw',np.clip(abs(diff(a['raw']))-v,-.28,.28)*4.),('cnn',np.clip(.5*a['cnn']-v,-.28,.28)*4.),
       ('mlp',np.clip(.5*a['mlp']-v,-.28,.28)*4.),('still',still),('stair',stairs),
       ('baro',np.minimum(1.,abs(a['baro']))),('spin',spin),('off',off)]:
        add('stride_'+k,d*x)
    add('yaw',1j*d*np.clip(a['yaw'],-.65,.65))
    add('turn',1j*d*np.clip(a['spin'],-.85,.85))
    for r in (.32,.065,.014,.003):
        ph=sm(a['phase'],r)
        delta=norm(local*ph)*norm(d.conj());trust=np.minimum(1.,3.*abs(ph))*a['gyro']
        shift=1j*d*delta.imag*trust
        add(f'gyro_{r}',shift);add(f'gyro_uncertain_{r}',shift*off)
        add(f'gyro_turn_{r}',shift*spin);add(f'gyro_conf_{r}',shift*abs(ph))
        add(f'gyro_cos_{r}',d*(delta.real-1.)*trust)
    for j,(sine,scale) in enumerate(innovation(a,p)):
        add('radio_angle_'+str(j),1j*d*sine)
        add('radio_speed_'+str(j),d*scale)
    z=np.stack(cols,axis=1)
    assert np.isfinite(z).all()
    return z,names

def endpoints(a,ix,y):
    x,names=basis(a);P=a['p'];t=a['t']
    integrated=np.cumsum(x,axis=0)
    j=np.r_[0,ix];z=np.r_[0j,y];good=np.cumsum(a['ok'].astype('i'))
    spans=[]
    for stride in [1,2,4,8,16]:
        if len(j)<=stride:continue
        h=j[stride:];l=j[:-stride];dt=t[h]-t[l]
        delta=z[stride:]-z[:-stride]
        allow=(dt>=3.)&(dt<=300.)&(abs(delta)<=dt*3.)&(good[h]-good[l]>=.88*(h-l))
        if allow.any():
            dx=integrated[h]-integrated[l];dy=delta-(P[h]-P[l])
            spans.append((dx[allow],dy[allow],dt[allow],np.full(allow.sum(),stride)))
    return spans,names

CONFIG={
 'short':dict(reg=.025,span=1,radio=False),
 'long':dict(reg=.025,span=16,radio=False),
 'soft':dict(reg=.12,span=16,radio=True),
 'reactive':dict(reg=.009,span=8,radio=True),
 'localized':dict(reg=.04,span=2,radio=True),
}
def fit(pack,train,cfg):
    xx,dy,dt,stride,groups,names=pack
    assert len(train)>=2
    keep=np.isin(groups,train)&(stride<=cfg['span'])
    cols=np.array([cfg['radio'] or not k.startswith('radio_') for k in names])
    X=xx[keep][:,cols];g=groups[keep];st=stride[keep]
    width=np.clip(.9*np.sqrt(dt[keep])+1.,2.,16.)
    X=X/width[:,None];y=dy[keep]/width
    base=np.zeros(len(g))
    for s in train:
        levels=np.unique(st[g==s])
        for u in levels:
            w=(g==s)&(st==u)
            base[w]=1./(w.sum()*len(levels)*len(train))
    beta=np.zeros(X.shape[1])
    for k in range(16):
        dev=abs(y-X@beta)
        wt=base/np.sqrt(1.+(dev/.7)**2)
        A=(X.conj().T@(X*wt[:,None])).real
        b=(X.conj().T@(y*wt)).real
        new=np.linalg.solve(A+np.eye(len(beta))*cfg['reg'],b)
        if np.max(abs(beta-new))<1.e-6:beta=new;break
        beta=new
    full=np.zeros(len(names));full[cols]=beta
    return full,dict(examples=len(X),norm=float(np.linalg.norm(beta)),train=sorted(set(g)),
        before=float(base@abs(y)),after=float(base@abs(y-X@beta)))
def models(pack,train):
    report={};w=[]
    for name,cfg in CONFIG.items():
        beta,log0=fit(pack,train,cfg)
        report[name]=log0;w.append(beta)
    return np.stack(w,axis=1),report
def tracks(a,beta):
    X,_=basis(a)
    p=a['p'];d=diff(p)[:,None]
    # Restrict each half-second step. Coefficients are shared by every walk.
    inc=limit(d+limit(X@beta,.58*abs(d)),1.5)
    paths=np.cumsum(inc,axis=0)
    b=a['stage7']
    result={}
    for i,name in enumerate(CONFIG):
        q=paths[:,i]
        result['motion_'+name]=q
        result['drift_'+name]=display(b+limit(q-p,18.))
        result['mix_'+name]=.5*q+.5*b
    return result
def align(d,k,mode):
    # A k-fold harmonic automatically rotates when the device/hallway coordinate frame rotates.
    speed=abs(d);unit=d/np.maximum(.015,speed)
    recent=sm(unit,.33);steady=np.clip((abs(recent)-.52)/.42,0.,1.)
    weight=steady*np.minimum(.85,speed)
    def average(rate):
        signal=sm(weight*unit**k,rate)
        return signal/(sm(weight,rate)+.05)
    long=average(.007);short=average(.135)
    if mode=='local':
        theta=np.angle(long*np.conj(unit**k))/k
        certainty=np.minimum(1.,1.25*abs(long))*steady
    else:
        theta=np.angle(long*np.conj(short))/k
        certainty=np.minimum(1.,2.*abs(long)*abs(short))
    return d*np.exp(1j*theta*certainty)
def expand(a,z,names):
    extra={}
    for anchor in ('pdr','gyro_long','motion_long'):
        q=z[:,names.index(anchor)];d=diff(q)
        p4=np.cumsum(align(d,4,'local'))
        p8=np.cumsum(align(d,8,'local'))
        global0=np.cumsum(align(d,4,'drift'))
        extra['axis4_'+anchor]=p4
        extra['axis8_'+anchor]=p8
        extra['drift4_'+anchor]=global0
        extra['joint4_'+anchor]=display(a['stage7']+limit(p4-a['p'],18.))
    out=np.c_[z,np.stack(list(extra.values()),axis=1)]
    assert np.max(abs(np.diff(out,axis=0)),initial=0.)<=1.500001
    return out,[*names,*extra.keys()]
