"""Quarter-second observations with no destination, route time or reference sample."""
import numpy as np
from .dev import features, previous, DT


def cadence(obs, t):
    # trailing 4 s, analysis at 40 Hz. Never interpolate from the next sample.
    a = obs.sensors['TotalAcceleration']
    samples = t[:, None] + np.arange(-159, 1)[None, :]/40
    j = previous(a[:, 0], samples)
    valid = (j >= 0) & (samples-a[j, 0] < .10)
    v = np.where(valid, np.linalg.norm(a[j, 1:],axis=-1)-9.81, 0.)
    density = np.maximum(1,valid.sum(axis=1))
    v = (v - (v.sum(axis=1)/density)[:,None])*valid
    spec = abs(np.fft.rfft(v*np.hanning(160), n=400, axis=1))**2
    band = spec[:,12:27]
    freq = (band.argmax(axis=1)+12)/10
    power = band.max(axis=1)/np.maximum(.01,spec[:,3:70].sum(axis=1))
    q = np.percentile(v,[5,25,75,95],axis=1)
    return np.column_stack([np.sqrt((v*v).sum(axis=1)/density),
          q[3]-q[0],q[2]-q[1],freq,power,density/160,
          np.mean(abs(v[:,-20:]),axis=1),np.mean(abs(v),axis=1)])


def prepare(obs):
    t,x,h,ok,origin=features(obs)
    # A missing clock must never leak the last vector via a negative index.
    return t,np.column_stack([x,cadence(obs,t)]),np.where(ok,h['gyro'],np.nan),ok,origin


def speed(values,model):
    t,x,_,ok,_=values
    v=model.predict(x)
    # Preserve the speed prior across small turns. Keep true stops separate.
    out=np.zeros(len(t))
    momentum=1.1
    for i in range(len(t)):
        if not ok[i] or x[i,0]<.14:
            continue
        momentum=.8*momentum+.2*min(1.85,max(.45,v[i]))
        out[i]=momentum
    return out


def wrap(x):
    return (x+np.pi)%(2*np.pi)-np.pi


def cardinal(values,v):
    t,x,h,ok,origin=values
    last=origin.copy()
    points=np.full((len(t),2),np.nan)
    bias=0.
    for i,yaw in enumerate(h):
        if not ok[i]:
            continue
        theta=yaw+bias
        local=h[max(i-15,0):i+1]
        if v[i]>0:
            d=np.round(theta/(np.pi/2))*(np.pi/2)-theta
            if abs(d)<.56:
                if len(local)>=6 and np.all(np.isfinite(local)) and np.std(local)<.12:
                    bias=np.clip(bias+.075*d,-.55,.55)
                theta+=.9*d
            last=last+v[i]*DT*np.array([np.cos(theta),np.sin(theta)])
        points[i]=last
    return t,points
