"""Recompute private angular increments, never pass route or device keys to the model."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from . import cache, gyro
from .cache import sv, LOCAL, HERE, dev


def version():
    return {k:sv.train.digest(HERE/k) for k in ['cache.py','rotations.py','gyro.py']}


def file(i):
    return LOCAL/('rot-'+cache.name(i))


def generate(i):
    with sv.data() as z:
        raw = cache.sensor(z,i)
    a = cache.load(i)[0] if i in cache.REG else dev.load(i,dev.ready())
    t = a['t']
    delta = gyro.increments(raw,t)
    end = len(t)//2
    np.testing.assert_allclose(delta[:end],gyro.increments(raw,t[:end]),rtol=0,atol=1e-10)
    np.savez(file(i),delta=delta,t=t)
    print('Angular increments',i,len(t),flush=True)
    return file(i).name,sv.train.digest(file(i))


def load(i,t):
    info = sv.train.jsonfile(LOCAL/'rotations.json')
    if info['source']!=version() or sv.train.digest(file(i))!=info['files'][file(i).name]:
        raise ValueError('Rebuild rotations')
    with np.load(file(i),allow_pickle=False) as f:
        np.testing.assert_array_equal(f['t'],t)
        return f['delta']


def main():
    sv.private(LOCAL)
    src = version()
    with ProcessPoolExecutor(max_workers=4) as pool:
        files = dict(pool.map(generate,sv.ALL+cache.REG))
    if version()!=src:
        raise ValueError('Source changed')
    sv.train.dump(LOCAL/'rotations.json',dict(source=src,files=files))


if __name__=='__main__':
    main()
