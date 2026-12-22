"""Additional tilt-compensated, gyro-stabilised horizontal field channels."""
import re
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from field16 import magnetic, prepare
from field16.prepare import sv, cache
from . import stamps

LOCAL = sv.LOCAL/'vector_match'


def stabilise(field, gravity, yaw):
    # Work in the plane orthogonal to gravity. Screen top is +Y. The
    # unknown initial device yaw rotates all these vectors by one constant.
    y = np.zeros_like(gravity)
    y[:, 1] = 1.
    right = np.cross(y,gravity)
    strength = np.linalg.norm(right,axis=1)
    right /= strength.clip(.001)[:,None]
    forward = np.cross(gravity,right)
    h = np.sum(field*forward,axis=1)-1j*np.sum(field*right,axis=1)
    h *= np.exp(1j*yaw)
    h[strength < .4] = 0.
    return h


def read(raw,t,turn):
    if re.search(rb'^POSI;',raw,re.M):
        raise ValueError('Position label in query')
    grid = t[:,None]-np.arange(13)*.02
    sensor = magnetic._read(raw,b'MAGN',(0,2,3,4))
    values,seen = magnetic.at(sensor,grid,.18)
    m = np.median(values,axis=1)
    norm = np.linalg.norm(m,axis=1)
    up,gravity = magnetic._orientation(raw,t,grid)
    valid = gravity & (seen.sum(1)>=9) & (norm>3.) & (norm<300.)
    rotation,rot = magnetic._turns(raw,t)
    good = valid & rot & np.r_[False,valid[:-1]]
    corrected = magnetic._correct(m,rotation,good)
    h = stabilise(corrected,up,np.cumsum(turn)-.24*turn)
    h[~valid]=0.
    return h


def version():
    return stamps('sensors.py ../field16/magnetic.py ../field16/prepare.py ../outage/cache.py')


def path(i):
    return LOCAL/('horizontal-'+cache.name(i))


def compute(i):
    a = prepare.load(i)
    with sv.data() as z:
        raw = cache.sensor(z,i)
    t = a['t']
    h = read(raw,t,a['turn'])
    cut = len(t)//2
    prefix = b'\n'.join(r for r in raw.splitlines() if float(r.split(b';',2)[1])<=t[cut-1])
    np.testing.assert_allclose(read(prefix,t[:cut],a['turn'][:cut]),h[:cut],atol=1.e-8,rtol=0.)
    ok = abs(h)>0.
    np.testing.assert_allclose(abs(h[ok]),a['field'][ok,1],atol=1.e-7,rtol=0.)
    np.savez(path(i),h=h)
    print('sensor',len(t),int(ok.sum()),flush=True)
    return path(i).name,sv.train.digest(path(i))


def load(i):
    meta=sv.train.jsonfile(LOCAL/'sensors.json')
    p=path(i)
    if meta['source'] != version() or meta['files'][p.name]!=sv.train.digest(p):
        raise ValueError('Changed field channels')
    with np.load(p,allow_pickle=False) as f:
        return f['h']


if __name__=='__main__':
    sv.private(LOCAL)
    src=version()
    with ProcessPoolExecutor(max_workers=3) as pool:
        files=dict(pool.map(compute,prepare.ALL))
    if version()!=src:
        raise ValueError('Changed during extraction')
    sv.train.dump(LOCAL/'sensors.json',dict(source=src,files=files))
