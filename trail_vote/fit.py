"""Fit temporal scores on the five previous training partitions, excluding 2016."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from signal_sequence import prepare
from field16 import model, memory, portable
from field16.prepare import sv
from match_guard import sources, relative, train
from . import HERE, stamps, tracks

LOCAL = sv.LOCAL/'trail_vote'
FILE = LOCAL/'temporal.npz'


def version():
    return stamps('tracks.py fit.py ../match_guard/train.py ../match_guard/relative.py '
                  '../match_guard/sources.py ../match_guard/fit.json ../field16/memory.py '
                  '../field16/portable.py ../signal_sequence/prepare.py')


def locate(query, bank, n):
    z = np.zeros((n, 32), complex)
    p = np.zeros((n, 32))
    for f in np.intersect1d(query.floor, bank.floor):
        x, y = query.level(f).trail, bank.level(f)
        keys = relative.key(x), relative.key(y.trail)
        for i, j, d in relative.pairs(x, y.trail, keys):
            k = x.tick[i]
            z[k, :j.shape[1]] = y.z[j]
            p[k, :j.shape[1]] = .30*np.exp(-d/4.)
    return memory.clusters(z, p, np.zeros_like(p))


def examples(samples, rows):
    marks = [r['mark'] for r in rows]
    for queries, atlas in train.blocks(marks):
        bank = model.union([samples[i][1] for i in atlas])
        for i in queries:
            query = samples[i][0]
            tick = query.trail.tick
            if not len(tick):
                continue
            row = rows[i]
            t, v = row['t'], row['v']
            # For survey supervision only: the measured floor determines
            # the reference subset and prevents cross-floor histories.
            m = row['mark']
            f = m[(m[:, 0].searchsorted(t, side='right')-1).clip(0), 3]
            np.testing.assert_array_equal(f[tick], query.floor)
            peaks = locate(query, bank, len(t))
            loc, feat, valid = tracks.history(peaks, f, v, tick)
            if valid.any():
                yield feat, abs(loc-query.z[:, None]), valid


def source(year):
    with threadpool_limits(limits=1):
        data = sources.load(year)
        rows = prepare.train(year, prepare.ready())
        stream = list(examples(data, rows))
        x, d, m = (np.concatenate(a) for a in zip(*stream, strict=True))
        print(year, len(stream), len(x), m.sum(), ((d <= 5.) & m).sum(), flush=True)
        return x, d, m, len(stream)


def learn(raw):
    x, d, m, _ = (list(a) for a in zip(*raw, strict=True))
    x, d, m = np.concatenate(x), np.concatenate(d), np.concatenate(m)
    if not np.isfinite(x).all() or not np.isfinite(d).all():
        raise ValueError('Nonfinite training examples')
    target = .50*(d[m] <= 5.)+.50*np.exp(-.5*(d[m]/3.75)**2)
    net = HistGradientBoostingRegressor(max_leaf_nodes=11, max_iter=80,
          min_samples_leaf=95, l2_regularization=8., learning_rate=.075, random_state=894,
          early_stopping=False).fit(x[m], target)
    return net, x[m]


def diagnostic(model, record):
    x, d, valid, logs = record
    p = tracks.score(model, x, valid)
    i = np.arange(len(x))
    # Diagnostic only. Training anchors may have been interpolated and
    # array rows are correlated, so these are never end-to-end metrics.
    j = np.where(valid, p, -1.).argmax(1)
    ok = (d <= 5.) & valid
    strong = valid[i, j] & (p[i, j] >= .5)
    return dict(logs=logs, pairs=int(valid.sum()), within=int(ok.sum()), queries=len(d),
                active=int(valid.any(1).sum()), any4=int(ok.any(1).sum()), first=int(ok[:, 0].sum()),
                ranked=int(ok[i, j].sum()), strong=int(strong.sum()), good=int((strong & ok[i, j]).sum()))


def load():
    fit = sv.train.jsonfile(HERE/'fit.json')
    if fit['source'] != version() or fit['weight_sha256'] != sv.train.digest(FILE):
        raise ValueError('Temporal model changed')
    return portable.Trees.read(FILE)


def main():
    sv.private(LOCAL)
    src = version()
    if sources.ready() != sv.train.jsonfile(HERE/'../match_guard/fit.json')['inputs']:
        raise ValueError('Unexpected survey cache')
    with ProcessPoolExecutor(max_workers=2) as pool:
        raw = dict(zip(train.YEARS, pool.map(source, train.YEARS), strict=True))
    sites = {}
    with threadpool_limits(limits=1):
        for yr, data in raw.items():
            net, _ = learn([d for k, d in raw.items() if k != yr])
            sites[yr] = diagnostic(net, data)
            print(yr, sites[yr], flush=True)
        net, X = learn(list(raw.values()))
        portable.Trees.encode(net).write(FILE)
        tree = portable.Trees.read(FILE)
        for i in range(0, len(X), 512):
            x = X[i:i+512]
            np.testing.assert_allclose(net.predict(x), tree.predict(x), rtol=0., atol=1.e-12)
    if src != version():
        raise ValueError('Training changed')
    sv.train.dump(HERE/'fit.json', dict(source=src, weight_sha256=sv.train.digest(FILE),
                  trees=len(tree.left), width=tree.width, rows=len(X), sites=sites))


if __name__ == '__main__':
    main()
