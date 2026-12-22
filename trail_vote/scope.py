"""Check whether the training survey for each fold covers the query corridor."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from match_guard import train, sources
from field16 import model
from field16.prepare import sv
from signal_sequence import prepare
from . import HERE, stamps, fit, policy


def ranges(samples, rows):
    parts = []
    for queries, atlas in train.blocks([r['mark'] for r in rows]):
        bank = model.union([samples[i][1] for i in atlas])
        trees = {f: cKDTree(np.c_[z.real, z.imag]) for f in np.unique(bank.floor)
                 for z in (bank.z[bank.floor == f],)}
        for i in queries:
            x = samples[i][0]
            if not len(x.z):
                continue
            dist = np.full(len(x.z), np.inf)
            for f, tree in trees.items():
                selected = x.floor == f
                z = x.z[selected]
                if len(z):
                    dist[selected] = tree.query(np.c_[z.real, z.imag])[0]
            if np.isfinite(dist).any():
                parts.append(dist)
    return np.concatenate(parts)


def site(year, sites):
    with threadpool_limits(limits=1):
        net, _ = fit.learn([v for k, v in sites.items() if k != year])
        x, d, valid, logs = sites[year]
        prior = policy.read('fit')['sites'][year]
        if fit.diagnostic(net, sites[year]) != prior:
            raise ValueError('Different calibration')
        p = fit.tracks.score(net, x, valid)
        j = np.where(valid, p, -1.).argmax(1)
        i = np.arange(len(x))
        strong = valid[i, j] & (p[i, j] >= .5)
        distance = ranges(sources.load(year), prepare.train(year, prepare.ready()))
        if len(distance) != len(x):
            raise ValueError('Coverage mismatch')
        eligible = distance <= 5.
        good = (d <= 5.) & valid
        return dict(queries=len(x), near=int(eligible.sum()), strong=int(strong.sum()),
                    strong_near=int(eligible[strong].sum()), any4=int(good[strong].any(1).sum()),
                    good=int((good[i, j] & strong).sum()))


if __name__ == '__main__':
    src = stamps('scope.py fit.json')
    with ProcessPoolExecutor(max_workers=2) as pool:
        raw = dict(zip(train.YEARS, pool.map(fit.source, train.YEARS), strict=True))
    results = {yr: site(yr, raw) for yr in train.YEARS}
    sv.train.dump(HERE/'scope.json', dict(source=src, sites=results))
