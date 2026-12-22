"""Study short uniaxial vibration vs real measured motion, no location labels as inputs."""
import numpy as np
from .shake import speed,simulated,read_local,at,HERE,verify

def reliable(acc,t):
    v,ok=speed(acc,t)
    # Orientation-invariant concentration of total 3D energy in one spatial
    # axis and a single oscillation frequency. A rejection is *not* a stop.
    times=t[:,None]-np.arange(100)[None,:]*.02
    a,valid=at(acc,times,.08)
    a-=a.mean(1,keepdims=True)
    cov=np.swapaxes(a,1,2)@a/100.
    e=np.maximum(np.linalg.eigvalsh(cov),0)
    total=e.sum(1)
    spec=abs(np.fft.rfft(a,n=256,axis=1))**2
    power=np.sum(spec[:,5:52],axis=2).max(axis=1)/(5000*np.maximum(total,1e-10))
    reject=valid.all(1)&(total>.35**2)&(e[:,:2].sum(1)<.10*total)&(power>.75)
    return np.where(reject,0.,v),ok&~reject

def assess(a,t):
    v,ok=speed(a,t)
    _,passing=reliable(a,t)
    return dict(frames=len(t),usable=int(ok.sum()),rejected=int((ok&~passing).sum()))

if __name__=='__main__':
    from accel_only.train import data
    cases={}
    for key,params in [('stationary',(1,0)),('two',(2,3)),('four',(4,4)),('six',(6,7)),
                       ('tilted',(3,5,1.27,.06)),('noisy',(3,5,.48,.5)),
                       ('noninteger',(2.27,3.2,.67,.09)),('chaotic',(4.,2.,.14,1.))]:
        cases[key]=assess(*simulated(*params))
    real=[]
    for name,x in read_local('validation'):
        if not len(x['GYRO']):
            t0=x['POSI'][0,0]
            t=t0+np.arange(1,int((x['ACCE'][-1,0]-t0)*2)+1)*.5
            real.append(assess(x['ACCE'],t))
    cases['ipin17']={k:sum(r[k] for r in real) for k in ('frames','usable','rejected')}
    q=[assess(a,t) for _,_,a,t,_ in data('val')[0]]
    cases['wudataset']={k:sum(r[k] for r in q) for k in ('frames','usable','rejected')}
    print(cases)
    verify(HERE/'oscillation.json',cases)
