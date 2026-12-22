"""Fit on the 2018, 2019, 2020, 2022 and 2025 development TRAIN partitions.

For each year construct four query blocks. A query cannot match its own
record, including its reverse-indexed trail. Use survey coordinates as
pair supervision, never as features. No 2016 data are needed here.
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from field16 import model, portable
from . import relative, HERE, LOCAL, stamps, sv

YEARS = ('2018', '2019', '2020', '2022', '2025')
WEIGHTS = LOCAL/'cross.npz'


def version():
    return stamps('__init__.py train.py sources.py relative.py ../field16/sequence.py ../field16/portable.py '
                  '../corridor_bank/crossfit.py ../signal_match/gate.py ../signal_match/score.py')


def blocks(markers):
    from corridor_bank.crossfit import split_indices
    for _, atlas, queries in split_indices(markers):
        yield queries, atlas


def build(samples, markers):
    if set(samples) != set(range(len(markers))):
        raise ValueError('Incomplete survey')
    for queries, atlas in blocks(markers):
        x = model.union([samples[i][0] for i in queries])
        y = model.union([samples[i][1] for i in atlas])
        qid = np.repeat(queries, [len(samples[k][0].z) for k in queries])
        bid = np.repeat(atlas, [len(samples[k][1].z) for k in atlas])
        for f in np.intersect1d(x.floor, y.floor):
            a, b = x.level(f), y.level(f)
            u, v = qid[x.floor == f], bid[y.floor == f]
            keys = relative.key(a.trail), relative.key(b.trail)
            for i, j, d2 in relative.pairs(a.trail, b.trail, keys):
                features = relative.descriptors(a.trail, b.trail, i, j, d2)
                dist = abs(a.z[i, None]-b.z[j]).ravel()
                yield features, dist, np.repeat(u[i], j.shape[1]), v[j.ravel()]


def site(year):
    from . import sources
    with threadpool_limits(limits=1):
        samples = sources.load(year)
        from signal_sequence import prepare
        markers = [w['mark'] for w in prepare.train(year, prepare.ready())]
        X, D, Q, B = (np.concatenate(c) for c in zip(*build(samples, markers), strict=True))
        count = len(D)
        if count > 150000:
            keep = np.random.default_rng(int(year)).choice(count, 150000, replace=False)
            X, D, Q, B = (a[keep] for a in (X, D, Q, B))
        if np.any(Q == B):
            raise ValueError('Self match')
        info = dict(logs=len(samples), used_logs=len(np.union1d(Q, B)),
                    query_logs=len(np.unique(Q)), atlas_logs=len(np.unique(B)), queries=sum(len(x.z) for x, _ in samples.values()),
                    atlas=sum(len(y.z) for _, y in samples.values()), pairs=count,
                    used=len(D), near=int((D <= 5.).sum()), width=X.shape[1])
        print(year, info, flush=True)
        return X, D, info


def fit(x, d):
    if not np.isfinite(x).all() or not np.isfinite(d).all() or (d < 0.).any():
        raise ValueError('Invalid training pairs')
    target = .55*np.exp(-.5*(d/4.)**2)+.45*(d <= 5.)
    net = HistGradientBoostingRegressor(max_leaf_nodes=15, max_iter=90, learning_rate=.075,
              min_samples_leaf=120, l2_regularization=12., early_stopping=False, random_state=1726)
    return net.fit(x, target)


def load():
    info = sv.train.jsonfile(HERE/'fit.json')
    if info['source'] != version() or info['weight_sha256'] != sv.train.digest(WEIGHTS):
        raise ValueError('Different model version')
    return portable.Trees.read(WEIGHTS)


def main():
    from . import sources
    sv.private(LOCAL)
    src, inputs = version(), sources.ready()
    with ProcessPoolExecutor(max_workers=2) as pool:
        raw = list(pool.map(site, YEARS))
    x, d, records = zip(*raw, strict=True)
    x, d = np.vstack(x), np.concatenate(d)
    with threadpool_limits(limits=1):
        net = fit(x, d)
        portable.Trees.encode(net).write(WEIGHTS)
        tree = portable.Trees.read(WEIGHTS)
        for i in range(0, len(x), 1024):
            batch = x[i:i+1024]
            np.testing.assert_allclose(net.predict(batch), tree.predict(batch), atol=1.e-12, rtol=0.)
    if src != version() or inputs != sources.ready():
        raise ValueError('Training corpus changed')
    info = dict(source=src, inputs=inputs, sites=dict(zip(YEARS, records, strict=True)),
                pairs=len(x), near=int((d <= 5.).sum()), trees=len(tree.left), width=tree.width,
                weight_sha256=sv.train.digest(WEIGHTS), local_weight_bytes=WEIGHTS.stat().st_size)
    sv.train.dump(HERE/'fit.json', info)
    print(info['pairs'], info['near'], info['width'], info['weight_sha256'])


if __name__ == '__main__':
    main()
