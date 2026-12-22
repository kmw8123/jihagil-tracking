"""Learn a shared mounting angle and stride multiplier on surveyed horizontal chords."""
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
import numpy as np
from tracking.train import xy
from . import survey as sv, development as dev, odometry

FOLDER = sv.LOCAL/'inertial'


def examples(t, velocity, marks):
    points = xy(marks,marks[0,1:3])
    target = np.diff(points[:,0]+1j*points[:,1])
    k = np.searchsorted(t,marks[:,0],side='right')
    predicted = np.diff(np.r_[0j,velocity.cumsum()][k])
    use = ((np.diff(marks[:,3])==0)&(abs(target)>=6.)&(abs(predicted)>=3.) &
           (np.diff(marks[:,0])<=45.))
    return target[use]/predicted[use]


def solve(parts):
    ratios = np.concatenate(parts)
    if len(ratios)<12:
        raise ValueError('Too few horizontal chords')
    # Median individual scale and circular median residual with bounded adjustment.
    shift = np.angle(np.exp(1j*np.angle(ratios)).sum())
    centre = shift+np.median(np.angle(ratios*np.exp(-1j*shift)))
    use = abs(np.angle(ratios*np.exp(-1j*centre))) < .70
    scale = np.clip(np.median(abs(ratios[use])),.80,1.25) if use.any() else 1.
    return float(scale), float(np.clip(centre,-.52,.52))


def apply(raw, factor):
    scale, angle = factor
    return dict(raw,v=raw['v']*(scale*np.exp(1j*angle)))


def file(pair):
    sv.member(pair)
    return FOLDER/('%d_%d.npz'%pair)


def version():
    return {k:sv.train.digest(sv.HERE/k) for k in ('calibration.py','development.json',
                                               'odometry.py','convert.py')}


def prepare(pair):
    with threadpool_limits(limits=1), sv.data() as z:
        a = dev.load(pair,dev.ready())
        b = sv.convert.query(z.read(sv.member(pair)))
        x = odometry.motion(b, a['t'], a['v'])
        if any(not np.isfinite(v).all() or v.shape!=a['v'].shape for v in x.values()):
            raise ValueError('Invalid inertial estimate')
        np.savez(file(pair), **x)
        factors = examples(a['t'],x['v'],a['reference'])
        print('Displacement ready',pair,len(factors),
              round(float(np.median(abs(np.angle(factors,deg=True)))),1),flush=True)
        return file(pair).name,sv.train.digest(file(pair))


def load(pair):
    meta = sv.train.jsonfile(FOLDER/'survey.json')
    if meta['source']!=version() or meta['files'][file(pair).name]!=sv.train.digest(file(pair)):
        raise ValueError('Rebuild motion')
    with np.load(file(pair),allow_pickle=False) as f:
        return dict(f)


def fit(omit=None):
    # Only measurements from the registered training routes supply these
    # coefficients. Matched phone tracks never straddle the fold boundary.
    meta = dev.ready()
    pieces = []
    for pair in sv.split(omit)[0]:
        a = dev.load(pair,meta)
        pieces.append(examples(a['t'],load(pair)['v'],a['reference']))
    return solve(pieces)


if __name__=='__main__':
    sv.private(FOLDER)
    source = version()
    with ProcessPoolExecutor(max_workers=3) as pool:
        files = dict(pool.map(prepare,sv.ALL))
    if source!=version():
        raise ValueError('Changed source')
    sv.train.dump(FOLDER/'survey.json',dict(source=source,files=files))
    print('Motion fit', fit())
