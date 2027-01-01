"""Estimate rotation rate correction exclusively from training phones."""
import numpy as np

def rate(a,x):
    k=int(x["start"]*2)
    dt=a["t"]-a["t"][k]-.25
    q=a["cam"]
    actual=(q+np.roll(q,1))/q[k]*1j
    good=(a["ids"]==a["ids"][k])&(dt>8.)&np.isfinite(actual)&(abs(actual)>1.6)
    # Robust through-origin fit. Long baselines hold more information about bias.
    if sum(good)<15:
        return None
    time=dt[good]
    err=np.angle(actual[good]/x["head"][good])
    z=np.median(err/time)
    for _ in range(4):
        w=np.minimum(1.,np.deg2rad(2)/np.maximum(.0001,abs(err-z*time)))
        z=np.sum(err*time*w)/np.sum(time*time*w)
    return float(z)

def calibrate(raw,X,train):
    obs={k:rate(raw[k],X[k]) for k in train}
    return {platform:float(np.median([r for k,r in obs.items()
                  if bool(raw[k]["ios"])==platform and r is not None] or [0.]))
            for platform in (False,True)}

def apply(x,omega,method="walk"):
    h=x[method]*np.exp(1j*omega*np.maximum(0.,np.arange(len(x["head"]))/2-x["start"]-.25))
    return dict(x,head=h)
