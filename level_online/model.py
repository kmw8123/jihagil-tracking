"""Online candidate evidence. The launch floor is the only supplied reference."""
import numpy as np
from scipy.special import expit
from tracking.motion import at
from level_trace import model as trace
from altitude_transfer import pressure as bar
from altitude_transfer.pressure import require


def lag(x,count):
    return x[np.maximum(0,np.arange(len(x))-count)]


def motion(t,acc,gyro):
    """Calibrated units, sampled at 20 Hz at or before each half-second output."""
    columns = []
    for seconds in (1,3,8):
        grid = t[:,None]-np.arange(20*seconds)/20.
        a,ok = at(acc,grid,.18)
        g,valid = at(gyro,grid,.18)
        raw = np.linalg.norm(a,axis=2)
        mag = np.where(ok,raw-9.80665,0.)
        # Projection is only a proxy for vertical motion under handset rotation.
        up = a.sum(1)
        up /= np.linalg.norm(up,axis=1,keepdims=True).clip(.001)
        vertical = (a*up[:,None,:]).sum(2)
        across = np.sqrt(np.maximum(0.,raw**2-vertical**2))
        yaw = (g*up[:,None,:]).sum(2)
        rotation = np.linalg.norm(g,axis=2)
        cols = [ok.mean(1),valid.mean(1),mag.std(1),mag.mean(1),
                mag.max(1),mag.min(1),abs(np.diff(mag,axis=1)).mean(1),
                np.where(ok,vertical-9.80665,0.).std(1),across.mean(1),
                yaw.mean(1),abs(yaw).mean(1),rotation.std(1),rotation.mean(1)]
        columns.extend(cols)
    return np.stack(columns,1)


def features(obs,raw,start,net,profile):
    require(set(raw)=={'ACCE','PRES','GYRO'} and set(obs)==set(trace.FIELDS),'Unexpected feature channel')
    t = obs['t']
    n = len(t)
    levels,z,_ = profile
    require(len(levels)>1 and start in levels and np.array_equal(levels,net['levels']),'Local map')
    size = (n,len(levels))
    i = np.arange(n)
    first = int(np.searchsorted(levels,start))
    scans = trace.scans(obs,net)
    ticks,votes = scans
    latest = np.searchsorted(ticks,i,side='right')
    age = i-np.r_[-100,ticks][latest]
    now = np.vstack([np.zeros(len(levels)),votes])[latest]
    now[age>16] = 0
    former = lag(now,8)
    old = lag(now,16)
    axis = trace.track(net,scans,start,n,4,True)[:,None]
    peak = levels[now.argmax(1)][:,None]
    def tile(a):
        return np.broadcast_to(a,size)
    def col(a):
        return tile(a[:,None])
    data = [now,former,old,now-former,former-old,col(now.max(1)),
            now-col(now.max(1)),col(age.clip(0,20)/2.),peak-levels,
            axis-levels,abs(axis-levels),lag(axis,8)-levels,lag(axis,16)-levels,
            tile(levels-start),tile(levels==levels[0]),tile(levels==levels[-1])]
    p = raw['PRES']
    clock = np.r_[t[0]-.5,t]
    values = bar.read_pressure(p,clock,'early')
    present = np.isfinite(values[1:])&np.isfinite(values[0])
    h = -8434.5*np.log(values[1:]/values[0]) if np.isfinite(values[0]) else np.zeros(n)
    h = np.where(present,h,0.)
    base = np.zeros((n,3))
    base[:,2] = start
    reference = bar.correct(t,base,p,start,profile,'early')[:,2]
    delta = h[:,None]+z[first]-z
    delta = np.where(present[:,None],delta,0.)
    direction = np.sign(levels-axis)
    data += [col(present),delta,abs(delta),col(h),
             np.where(present[:,None],levels-reference[:,None],0.)]
    for count in (2,6,12,24):
        slope = col(h-lag(h,count))
        data.extend((slope,abs(slope),direction*slope,abs(delta+.5*slope)))
    x = np.stack(data,2)
    u = motion(t,raw['ACCE'],raw['GYRO'])
    imu = np.broadcast_to(u[:,None,:],(*size,u.shape[1]))
    require(np.isfinite(x).all() and np.isfinite(imu).all(),'Undefined feature')
    return dict(no_motion=x.astype('f4'),online=np.concatenate((x,imu),2).astype('f4')),present|(age<=12)


def predict(x,weights):
    require(x.shape[-1]==weights['dimension'] and np.isfinite(x).all(),'Feature size mismatch')
    a = x.reshape(-1,x.shape[-1]).astype('f4')
    values = np.full(len(a),weights['intercept'],float)
    for tree in weights['trees']:
        left,right,key,threshold,leaf = (np.asarray(v) for v in tree)
        j = np.zeros(len(a),int)
        for _ in range(3):
            k = key[j].clip(0)
            new = np.where(a[np.arange(len(a)),k]<=threshold[j],left[j],right[j])
            j = np.where(left[j]<0,j,new)
        require((left[j]<0).all(),'Deeper than exported model')
        values += leaf[j]
    return expit(values).reshape(x.shape[:-1])


def apply(base,scores,live,levels):
    require(scores.shape==(len(base),len(levels)) and len(levels)>=2 and live.shape==(len(base),)
            and np.isfinite(scores).all() and np.all((scores>=0)&(scores<=1)),'Invalid score')
    mixed = .75*scores+.25*lag(scores,1)
    top = mixed.max(1)
    second = np.partition(mixed,-2,axis=1)[:,-2]
    allow = live & (top>=.65) & (top-second>=.2) & np.isfinite(base).all(1)
    result = base.copy()
    result[allow,2] = levels[mixed[allow].argmax(1)]
    return result
