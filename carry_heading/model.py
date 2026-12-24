"""Sensor-only relative yaw and speed features with a single supplied launch interval."""
import numpy as np
from scipy.spatial.transform import Rotation
from carry_cap.records import require
from carry_distance.model import inputs
from field_turn.inertial import prefix
from tracking.motion import at

RATE = 100
CLIP = np.deg2rad(25.)


def unit(x):
    length = np.linalg.norm(x,axis=-1,keepdims=True)
    require((length>1.e-8).all(),'No gravity estimate')
    return x/length


def project(acc,gyro):
    """Return the completed 1 s and 0.5 s device axes. First second initializes gravity."""
    for x in (acc,gyro):
        require(x.ndim==2 and x.shape[1]==4 and np.isfinite(x).all()
                and (np.diff(x[:,0])>=0).all() and x[0,0]<=0.,'Invalid input clock')
    n = int(2*min(acc[-1,0],gyro[-1,0]))
    require(n>=4,'Short walk')
    grid = np.arange(n*50+1)/RATE
    t = gyro[:,0]
    clock = np.union1d(grid,t[(t>=0.) & (t<=grid[-1])])
    g,vg = at(gyro,clock,.08)
    a,va = at(acc,grid[1:],.08)
    require(vg.all() and va.all(),'Missing inertial samples')
    vec = np.zeros_like(g)
    vec[1:] = .5*(g[1:]+g[:-1])*np.diff(clock)[:,None]
    r = prefix(Rotation.from_rotvec(vec).as_matrix())[clock.searchsorted(grid[1:])]
    earth = (r@a[:,:,None]).reshape(-1,3)
    init = unit(earth[:100].mean(0))
    east = unit(np.cross(init,np.eye(3)[np.argmin(abs(init))]))
    basis = east+1j*np.cross(init,east)
    def level(width):
        num = len(earth)//width
        mean = earth[:num*width].reshape(num,width,3).mean(1)
        up = mean.copy()
        for lag in range(1,300//width):
            up[lag:] += mean[:-lag]
        up = unit(up)
        axis = np.cross(up,init)
        rot = np.arctan2(np.linalg.norm(axis,axis=1),up@init)
        correction = Rotation.from_rotvec(axis*(rot/np.linalg.norm(axis,axis=1).clip(1.e-9))[:,None])
        h = basis @ correction.as_matrix()
        return np.einsum('bi,btij->btj',h,r[:num*width].reshape(num,width,3,3))
    return level(100),level(50),a


def direction(axes,initial,a):
    """Yaw perturbations around the projected course. No trajectory or orientation labels."""
    n,width,_ = axes.shape
    phase = axes@initial.conj()
    mean = phase.mean(1)
    heading = np.empty(n,complex)
    point = 1.+0j
    for i,z in enumerate(mean):
        if abs(z)>1.e-6:
            point = z/abs(z)
        heading[i] = point
    local = phase*heading.conj()[:,None]
    sub = local.reshape(n,5,-1).mean(2)
    sub /= abs(sub).clip(.2)
    delta = heading*np.r_[heading[0],heading[:-1]].conj()
    earlier = np.r_[delta[0],delta[:-1]]
    swing = sub[:,-1]*sub[:,0].conj()
    jitter = np.abs(np.diff(local,axis=1)).sum(1).clip(0,4.)
    energy = np.linalg.norm(a[:n*width],axis=1).reshape(n,width).std(1)
    high = ((energy-1.3)/3.5).clip(0.,1.)
    bank = np.c_[sub.imag,delta.imag,earlier.imag,swing.imag,
                 swing.imag*(1.-swing.real),delta.imag*(1.-delta.real),swing.imag*jitter]
    return heading,np.c_[bank,bank*high[:,None]]


def sensors(acc,gyro,launch):
    """launch is the end of the known launch interval, in whole seconds."""
    full,half,a = project(acc,gyro)
    require(2<=launch<=len(full),'Invalid launch')
    if np.array_equal(acc[:,0],gyro[:,0]):
        paired = np.c_[acc,gyro[:,1:]]
    else:
        from carry_evidence.running import align
        paired = align(acc,gyro,0.)
    initial = full[launch-1].mean(0)
    out = {}
    for key,axes,hz in (('whole',full,1),('half',half,2)):
        axis,x = direction(axes,initial,a)
        v = inputs(paired,np.arange(hz,len(axes)+1)/hz)
        # No prediction is scored before the launch interval.
        if hz==2:
            v = np.vstack([v[0],v])
        anchor = x[(launch-1)*hz:launch*hz].mean(0)
        out[key] = dict(axis=axis,features=x,anchor=anchor,speed=v,start=launch*hz,hz=hz)
    return out


def pair_rows(axis,x,d,ok,hz,start):
    """Learn differences between past and current local offsets, not absolute station headings."""
    n = len(d)
    require(axis.shape==d.shape==ok.shape and len(x)==n and 0<=start<=n,'Bad direction rows')
    usable = ok & (abs(d)>=.5/hz) & (np.arange(n)>=start)
    offset = d*axis.conj()
    rows,labels = [],[]
    for k in (1,2,4):
        j = np.flatnonzero(usable[k:] & usable[:-k])+k
        rows.append(x[j]-x[j-k])
        labels.append(np.angle(offset[j]*offset[j-k].conj()))
    return np.vstack(rows),np.concatenate(labels)


def regression(x,y,mass):
    require(x.shape[0]==len(y)==len(mass)>0 and (mass>0).all() and
            np.isfinite(x).all() and np.isfinite(y).all(),'Invalid rotation targets')
    mass = mass/mass.sum()
    scale = np.sqrt(mass@(x*x)).clip(.05)
    z = x/scale
    beta = np.zeros(z.shape[1])
    for _ in range(12):
        e = y-z@beta
        weight = mass/np.maximum(1.,np.abs(e)/np.deg2rad(20.))
        gram = z.T*weight
        beta = np.linalg.solve(gram@z+.05*np.eye(len(beta)),gram@y)
    return dict(beta=(beta/scale).tolist())


def speed(inputs,model):
    z = ((inputs-model['mean'])/model['scale']).clip(-6.,6.)
    u = np.tanh(z@np.asarray(model['w'])+model['b'])
    return (u@np.asarray(model['v'])+model['c']).clip(0.,3.)


def infer(s,model):
    """Return vectors in the reference frame of the initial direction."""
    delta = (s['features']-s['anchor'])@np.asarray(model['direction']['beta'])
    new_axis = s['axis']*np.exp(1j*delta.clip(-CLIP,CLIP))
    length = speed(s['speed'],model['distance'])/s['hz']
    start = s['start']
    return dict(raw=length[start:]*s['axis'][start:],corrected=length[start:]*new_axis[start:],
                axis=new_axis[start:])
