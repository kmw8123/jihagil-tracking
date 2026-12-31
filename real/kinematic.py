"""Kinematic alternatives. All positions are metres in a start-centred horizontal frame."""
import numpy as np
from scipy.signal import lfilter
def display(z):
    # Same recurrence as stage3_fixes.legacy.display, excluding its training imports.
    out=z.copy()
    for j in range(1,len(z)):
        d=z[j]-out[j-1]
        out[j]=out[j-1]+d*min(1.,1.5/max(1e-10,abs(d)))
    return out

def diff(p):return np.diff(p,prepend=p[0])
def ema(x,k):return lfilter([k],[1.,k-1.],x,axis=0)
def sm(x,k):
    scale=ema(np.ones(len(x)),k)
    return ema(x,k)/scale.reshape((len(x),)+(1,)*(np.ndim(x)-1))
def limit(x,r):return x*np.minimum(1.,r/np.maximum(abs(x),1.e-7))

def inertial(a):
    p=a['p'];raw=a['raw'];inc=diff(p);speed=abs(inc)
    valid=a['ok']&(speed>.02)
    heading=np.angle(diff(raw))
    gyro=a['local'];signal=a['phase']
    branches={'pdr':p,'raw':raw}
    for label,alpha in [('short',.26),('medium',.045),('long',.009)]:
        ph=sm(signal,alpha)
        th=np.where((abs(ph)>.05)&a['gyro'],gyro+np.angle(ph),heading)
        branches['gyro_'+label]=np.cumsum(np.exp(1j*th)*speed)
    # When recent compass phasors disagree, propagate local gyro longer.
    ph=sm(signal,.24);slow=sm(signal,.018)
    w=np.clip(abs(slow)/(.05+abs(ph)),0.,1.)
    adapted=ph*w+slow*(1-w)
    motion=np.exp(1j*np.where((abs(adapted)>.06)&a['gyro'],gyro+np.angle(adapted),heading))
    branches['gyro_adaptive']=np.cumsum(motion*speed)
    branches['velocity_small']=np.cumsum(np.minimum(speed,.665)*motion)
    branches['velocity_mlp']=np.cumsum(.5*a['mlp']*motion*valid)
    branches['velocity_cnn']=np.cumsum(.5*a['cnn']*motion*valid)
    branches['yaw_network']=np.cumsum(inc*np.exp(1j*a['yaw']))
    for d in [-45,-24,-11,11,24,45]:branches['yaw'+str(d)]=(p-p[0])*np.exp(1j*np.deg2rad(d))+p[0]
    for scale in [.79,.91,1.11,1.24]:branches['scale'+str(scale)]=p[0]+scale*(p-p[0])
    return branches

def radio_odometry(a,tracks):
    """Compare receiver and motion displacements so persistent position offsets cancel."""
    ix=a['index'];n=len(a['t']);z=a['z'];acc=a['acc']
    bank=np.stack(list(tracks.values()),axis=1);m=bank.shape[1]
    expected=np.zeros((len(ix)+1,m))
    pos=np.concatenate([[0j],z]);loc=np.vstack([bank[0],bank[ix]])
    at=np.r_[0,ix];sigma=np.r_[1.,acc]
    for horizon in (8,32,100):
        lo=np.minimum(np.maximum(0,np.arange(len(pos))-1),np.searchsorted(at,np.maximum(0,at-horizon)))
        move=pos-pos[lo];projected=loc-loc[lo];time=(at-at[lo])*.5
        valid=(time>1.)&(time<2*horizon)&(abs(move)>.7)
        rad=np.sqrt(2.5**2+(.27*(sigma+sigma[lo]))**2+(.11*time)**2)
        innovation=abs(move[:,None]-projected)/rad[:,None]
        cost=np.where(valid[:,None],np.log1p(innovation**2),0.)
        expected+=ema(cost,.085)
    prior=np.array([.8 if k.startswith(('yaw','scale')) else 0. for k in tracks])
    posterior=-3.*(expected-expected.min(1)[:,None])-prior
    weights=np.exp(posterior);weights/=weights.sum(1,keepdims=True)
    clock=np.searchsorted(ix,np.arange(n),side='right');probs=weights[clock]
    mean=(probs*bank).sum(1)
    stream=np.cumsum((probs*np.diff(bank,axis=0,prepend=bank[:1])).sum(1))
    blend=np.clip((clock-1.)/5.,0.,1.)
    q=a['p'];u=a['stage7']
    paths={'course_blend':q+(mean-q)*blend,'course_stream':q+(stream-q)*blend}
    paths['course_shift']=u+limit((mean-q)*blend,12.)
    if len(ix):
        # Register relative displacement against recent observations.
        k=np.maximum(0,np.searchsorted(at,at-40))
        c=loc[:,0]-loc[k,0];d=pos-pos[k]
        trust=np.clip(abs(c)/12.,0.,1.)/np.maximum(1.,abs(d-c)/18.)
        numerator=ema(c.conj()*d*trust,.065);denominator=ema(abs(c)**2*trust,.065)
        ratio=(numerator+75.)/(denominator+75.)
        factor=np.clip(abs(ratio),.75,1.25)*np.exp(1j*np.clip(np.angle(ratio),-.68,.68))
        paths['align_dynamic']=np.cumsum(diff(q)*factor[clock])
        paths['align_offset']=q*factor[clock]
    else:
        paths['align_dynamic']=q;paths['align_offset']=q
    return paths

def translated(a,paths):
    p=a['p'];ix=a['index'];z=a['z'];n=len(p)
    k=np.searchsorted(ix,np.arange(n),side='right')
    out={}
    for track in ['pdr','gyro_long','course_stream','align_dynamic']:
        q=paths[track]
        if len(ix):
            residual=z-q[ix]
            def hold(x):return np.r_[0j,x][k]
            delta=hold(ema(residual,.16))
            if track=='pdr':
                out['receiver_hold']=q+hold(residual)
                out['receiver_slow']=q+hold(ema(residual,.04))
                out['receiver_fast']=q+hold(ema(residual,.65))
                out['receiver_anchored']=q+hold(ema(residual-residual[0],.18))
                out['receiver_halfbias']=q+hold(ema(residual-.5*residual[0],.21))
                late=(q-sm(q,.108))[ix]
                out['receiver_lag']=q+hold(ema(residual+late,.21))
        else:
            delta=np.zeros(n,complex)
            if track=='pdr':
                for k0 in ['hold','slow','fast','anchored','halfbias','lag']:out['receiver_'+k0]=q
        out['updated_'+track]=q+delta
    return out

def model_filter(a):
    """Six robust extended Kalman filters for yaw, stride scale and correlated radio drift.
    The two delayed position states describe the expected coordinate reported after sensor lag.
    """
    n=len(a['t']);ix=a['index'];fix=a['z'];acc=a['acc']
    p=a['p'];d=diff(p)
    specs=[(.42,.15,5.,1.,.8),(.85,.23,7.,.68,.52),(.22,.1,12.,.32,.85),
           (.60,.12,4.,.10,.44),(.50,.22,12.,.95,.38),(.35,.12,5.,.055,.84)]
    m=len(specs)
    hd,sd,bd,alpha,scale=np.array(specs).T
    state=np.zeros((m,8))
    F0=np.tile(np.eye(8),(m,1,1))
    cov=F0.copy()
    cov[:,2,2]=hd**2;cov[:,3,3]=sd**2
    cov[:,4,4]=bd**2;cov[:,5,5]=bd**2
    Id=np.eye(8)
    H=np.zeros((2,8));H[0,4]=H[0,6]=H[1,5]=H[1,7]=1
    track=np.zeros((n,m),complex);pfix=0
    if not len(ix):return {'filter'+str(i):p for i in range(m)}
    for t in range(1,n):
        # pos x,y / heading / log scale / bias x,y / delayed x,y.
        F=F0.copy()
        vel=d[t]*np.exp(state[:,3]+1j*state[:,2])
        state[:,0]+=vel.real;state[:,1]+=vel.imag
        F[:,0,2]=-vel.imag;F[:,1,2]=vel.real
        F[:,0,3]=vel.real;F[:,1,3]=vel.imag
        state[:,2:4]*=.9994;F[:,2,2]=F[:,3,3]=.9994
        state[:,4:6]*=.995;F[:,4,4]=F[:,5,5]=.995
        state[:,6:8]+=alpha[:,None]*(state[:,:2]-state[:,6:8])
        F[:,6:8]=F[:,:2]*alpha[:,None,None]+F[:,6:8]*(1-alpha[:,None,None])
        speed=abs(d[t]);spin=min(3.,abs(a['spin'][t]))
        noise=.005+.054*speed*speed
        cov=F@cov@F.transpose(0,2,1)
        cov[:,0,0]+=noise;cov[:,1,1]+=noise
        cov[:,2,2]+=.00008+.0002*speed+.0009*spin
        cov[:,3,3]+=.00004*speed
        cov[:,4,4]+=.009975*bd**2;cov[:,5,5]+=.009975*bd**2
        cov[:,6,6]+=.03;cov[:,7,7]+=.03
        if pfix<len(ix) and ix[pfix]==t:
            y=np.array([fix[pfix].real,fix[pfix].imag])-state@H.T
            sigma=np.clip(acc[pfix]*scale,2.,42.)
            if pfix and abs(fix[pfix]-fix[pfix-1])<.10:sigma*=2.
            B=cov@H.T;S=H@B
            nr=(y*y).sum(1)/(S[:,0,0]+S[:,1,1]+2*sigma*sigma)
            variance=sigma**2*np.maximum(1.,nr/2.25)
            S[:,0,0]+=variance;S[:,1,1]+=variance
            K=B@np.linalg.inv(S)
            state+=np.einsum('ijk,ik->ij',K,y)
            state[:,2]=np.clip(state[:,2],-1.6,1.6)
            state[:,3]=np.clip(state[:,3],-.44,.44)
            J=Id-K@H
            cov=J@cov@J.transpose(0,2,1)+(K@K.transpose(0,2,1))*variance[:,None,None]
            pfix+=1
        track[t]=state[:,0]+1j*state[:,1]
    return {'filter'+str(i):track[:,i] for i in range(m)}

def generate(a):
    p=inertial(a)
    p.update(radio_odometry(a,p))
    p.update(translated(a,p))
    p.update(model_filter(a))
    base=a['stage7']
    paths={'stage7':base,**{k:display(v) for k,v in p.items()}}
    for k in ['stage6','margin','forward']:paths[k]=a[k]
    for k in ['raw','gyro_long','course_blend','align_dynamic','receiver_slow','receiver_fast','filter0','filter1','filter2','filter3','filter4','filter5']:
        paths['half_'+k]=.5*base+.5*paths[k]
    out=np.stack(list(paths.values()),axis=1)
    if (abs(np.diff(out,axis=0))>1.500001).any() or not np.isfinite(out).all():
        raise ValueError('invalid transition')
    return out,list(paths)
