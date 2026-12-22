"""Only the prediction path is required for runtime: NumPy and numeric weights."""
from pathlib import Path
import json
from functools import lru_cache
import numpy as np

HERE = Path(__file__).resolve().parent
NAMES = ('per_second', 'multi_scale')


def inputs(accgyro, t):
    """Time + six axes. Every observation is at or before the query grid point."""
    a = np.asarray(accgyro,float)
    t = np.asarray(t,float)
    if a.ndim!=2 or a.shape[1]!=7 or t.ndim!=1:
        raise ValueError('Expected N by 7 and one-dimensional query times')
    if len(a)==0 or not np.isfinite(a[:,0]).all() or np.any(np.diff(a[:,0])<0):
        raise ValueError('Expected time-ordered nonempty IMU')
    grid = t[:,None]-np.arange(99,-1,-1)/50
    i = np.searchsorted(a[:,0],grid,side='right')-1
    early = i<0
    i[early] = np.searchsorted(a[:,0],a[0,0],side='right')-1
    u = a[i,1:]
    ok = ((grid-a[i,0]<=.080000001)|early)&np.isfinite(u).all(2)
    if not np.all(ok) or not np.isfinite(t).all() or np.any(t<a[0,0]+1):
        raise ValueError('Invalid or missing IMU. Do not silently fill a missing window.')
    norm = lambda z:np.linalg.norm(z,axis=2)
    acc,gyro = u[:,:,:3],u[:,:,3:]
    pad = np.pad(acc,((0,0),(19,0),(0,0)),mode='edge')
    sums = np.pad(pad.cumsum(1),((0,0),(1,0),(0,0)))
    g = sums[:,20:]-sums[:,:-20]
    g /= np.maximum(1e-6,norm(g))[:,:,None]
    va = (acc*g).sum(2)
    vg = (gyro*g).sum(2)
    signals = np.stack([norm(acc)-9.80665, va-9.80665,norm(acc-g*va[:,:,None]),
                        norm(gyro),abs(vg),norm(gyro-g*vg[:,:,None])],axis=2)
    signals = np.sign(signals)*np.log1p(abs(signals))
    fields = []
    for length in (50,100):
        v = signals[:,-length:]
        m = v.mean(1)
        sd = v.std(1)
        z = v-m[:,None,:]
        fields.extend([m,sd,abs(z).mean(1),abs(z).max(1),abs(np.diff(v,axis=1)).mean(1)])
        for lag in (10,15,20,25,30):
            fields.append((z[:,lag:]*z[:,:-lag]).mean(1)/(sd**2+.001))
    return np.column_stack(fields).astype('f4')


@lru_cache(maxsize=1)
def weights():
    return json.loads((HERE/'weights.json').read_text(encoding='utf8'))


def predictions(x,state,arm):
    arr = lambda a:np.array(a,dtype='f4')
    z = np.clip((x-arr(state['mean']))/arr(state['std']),-6,6)
    out = []
    for params in state[arm]:
        h = z
        for j in range(0,len(params),2):
            h = h@arr(params[j])+arr(params[j+1])
            if j+2<len(params):
                h = np.maximum(h,0)
        out.append(h.ravel().clip(0,4))
    return np.vstack(out)


def distance(accgyro,t,arm='multi_scale'):
    """Meters covered during the prior second. Each t should be at least one second after start."""
    if arm not in NAMES:
        raise ValueError('Unknown experiment')
    return predictions(inputs(accgyro,t),weights(),arm).mean(0)
