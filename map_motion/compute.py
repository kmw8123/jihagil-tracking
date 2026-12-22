"""Cache location streams and proposals off-repository before grading."""
import cv2
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from outage.replay import ids
from . import inputs, motion, surface, stream, stamps, MODES, HERE
from .inputs import LOCAL, sv
from .pilot import ticks


def version():
    return stamps('stream.py filter.py pilot.py compute.py surface.py motion.py inputs.py stride.json '
                  '../trail_vote/choice.json ../trail_vote/development.json ../trail_vote/regression.json')


def path(i, mode, kind):
    return LOCAL/(kind+'-'+mode+'-'+inputs.cache.name(i))


def job(args):
    i, mode, kind = args
    cv2.setNumThreads(1)
    a = inputs.load(i)
    age = a[mode+'_age']
    geo = surface.surface(a)
    coef = motion.coefficients(i)
    events = zip(ticks(a, mode), age, strict=True)
    views, peaks, weights = stream.simulate(geo, a['launch'].item(), coef, kind, events)
    p = path(i, mode, kind)
    np.savez(p, **views, peaks=peaks, weights=weights)
    return p.name, sv.train.digest(p)


def meta(group, kind):
    return LOCAL/(kind+'-'+group+'.json')


def results(group, kind, i, mode):
    if i not in ids(group):
        raise ValueError('Different partition')
    p = path(i, mode, kind)
    manifest = sv.train.jsonfile(meta(group,kind))
    if manifest['source'] != version() or sv.train.digest(p) != manifest['files'][p.name]:
        raise ValueError('Stale outputs')
    with np.load(p,allow_pickle=False) as f:
        return {k:f[k] for k in stream.VARIANTS}, (f['peaks'], f['weights'])


def main(group, kind):
    if group == 'regression':
        from .policy import selected
        if selected()['kind'] != kind:
            raise ValueError('Different filter selected')
    src = version()
    jobs = [(i, m, kind) for m in MODES for i in ids(group)]
    with ProcessPoolExecutor(max_workers=3) as pool:
        files = {}
        for (i, mode, kind), (filename, sha) in zip(jobs, pool.map(job, jobs), strict=True):
            files[filename] = sha
            if i == ids(group)[-1]:
                print(group, mode, kind, len(files), flush=True)
    if src != version():
        raise ValueError('Changed source')
    sv.train.dump(meta(group,kind), dict(source=src, files=files))


if __name__ == '__main__':
    main(*sys.argv[1:])
