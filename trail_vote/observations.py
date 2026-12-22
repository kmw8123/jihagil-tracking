"""Ablation inputs built before receiving any measured checkpoint coordinates."""
import sys
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from threadpoolctl import threadpool_limits
from field16 import prepare, memory, predict as old
from field16.prepare import sv, cache
from match_guard import predict, options
from outage import replay
from . import HERE, stamps, fit, tracks

BRANCHES = ('relative', 'transfer', 'cross', 'memory')


def version():
    return stamps('observations.py fit.json tracks.py ../field16/memory.py ../field16/prepare.py '
                  '../field16/predict.py ../match_guard/options.py ../match_guard/predict.py')


def file(i):
    return fit.LOCAL/('hyp-'+cache.name(i))


def load(i):
    path = file(i)
    group = 'development' if i in sv.ALL else 'regression'
    meta = sv.train.jsonfile(fit.LOCAL/(group+'.json'))
    if meta['source'] != version() or meta['files'][path.name] != sv.train.digest(path):
        raise ValueError('Changed temporal inputs')
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def summarize(tree, peaks, levels, velocity, at=None):
    z, x, m = tracks.history(peaks, levels, velocity, at)
    prob = tracks.score(tree, x, m)
    # Keep enough information for the deterministic, non-learned comparator.
    return dict(z=z, prob=prob, active=m, mass=x[:, :, 3], share=x[:, :, 1],
                hits=x[:, :, 10], newest=x[:, :, 14], distance=x[:, :, 17])


def generate(i):
    with threadpool_limits(limits=1):
        tree = fit.load()
        a = prepare.load(i)
        level, v = a['none'][:, 2], a['velocity']
        d = predict.dataset(i)
        raw = old.load(i)
        hits = options.candidates(d)
        hits['memory'] = raw['field_z'], raw['field_p']
        out = {}
        for kind in BRANCHES:
            z, p = hits[kind]
            peaks = memory.clusters(z, p, np.zeros_like(p))
            pos, power = memory.consensus(*peaks, level, v)
            out[kind+'_pos'], out[kind+'_power'] = pos, power
            out[kind+'_leader'] = peaks[1][:, 0]
            if kind != 'relative':
                continue
            info = summarize(tree, peaks, level, v)
            end = len(v)//2
            prefix = summarize(tree, tuple(x[:end] for x in peaks), level[:end], v[:end])
            for k, value in info.items():
                np.testing.assert_array_equal(prefix[k], value[:end])
            out.update(info)
        path = file(i)
        np.savez_compressed(path, **out)
        print(i, len(v), int(out['active'].sum()), flush=True)
        return path.name, sv.train.digest(path)


def main(group):
    if group == 'regression':
        from .policy import selected
        selected()
    ids = replay.ids(group)
    src = version()
    with ProcessPoolExecutor(max_workers=3) as pool:
        files = dict(pool.map(generate, ids))
    if src != version():
        raise ValueError('Source changed')
    sv.train.dump(fit.LOCAL/(group+'.json'), dict(source=src, files=files))


if __name__ == '__main__':
    main(sys.argv[1])
