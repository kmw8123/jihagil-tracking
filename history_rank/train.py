"""Fit an expected gain over keeping the displayed location. Training data only."""
from collections import Counter
import numpy as np
import joblib
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from . import estimator as est, survey as sv
from .survey import OUT, HERE, digest, dump, jsonfile

FILE = OUT/'rank.joblib'


def version():
    return sv.code('history_rank/estimator.py', 'history_rank/survey.json', 'history_rank/DECISION.md',
                   'history_rank/train.py', 'route_transfer/online.py')


def examples(w, history, mode):
    s, view, z, q = (history[mode+'_'+key] for key in ('s', 'view', 'z', 'q'))
    y = w['mark'][1:]
    v = history['v']
    good, begin = est.segments(s, view, v)
    k = history['t'].searchsorted(y[:, 0], side='right')-1
    if (k < 0).any() or (y[:, 0]-history['t'][k] > .501).any():
        raise ValueError('Bad label clock')
    eligible = good[k] & (view[k, 2] == y[:, 3])
    truth = w['z'][1:]
    err = abs(est.coord(view)[k]-truth)
    stats = Counter(marks=len(k), eligible=int(eligible.sum()),
                    pass5=int((eligible & (err <= 5.)).sum()))
    potential = k[:, None]-np.array([0, 2, 4, 8])
    i, step = np.nonzero(eligible[:, None] & (potential >= begin[k, None]))
    if not len(i):
        return None, stats
    ticks = potential[i, step]
    u = np.cumsum(np.where(np.isfinite(v), v, 0j))
    reference = truth[i]-(u[k[i]]-u[ticks])
    options, x, valid = est.evidence(s, view, v, z, q, mode == 'research', ticks)
    if not valid.any():
        return None, stats
    d = abs(options-reference[:, None])
    utility = est.utility(d)
    target = utility-utility[:, :1]
    w = np.array([1., .65, .45, .25])[step]/np.maximum(valid.sum(1), 1)
    weights = np.broadcast_to(w[:, None], valid.shape)
    stats.update(pairs=int(valid.sum()), exact=int((valid & (step[:, None] == 0)).sum()),
                 gain=int(((d[:, :1] > 5.) & (d <= 5.) & valid).sum()),
                 loss=int(((d[:, :1] <= 5.) & (d > 5.) & valid).sum()))
    return (x[valid], target[valid], weights[valid]), stats


def fit():
    signature = version()
    meta = sv.ready()
    survey = jsonfile(HERE/'survey.json')
    if meta != dict(files=meta['files'], **survey):
        raise ValueError('Changed training histories')
    files = sv.rt.p.ready()
    train = []
    counts = {}
    for site in sv.SITES:
        counts[site] = {mode: Counter() for mode in sv.MODES}
        for i, w in enumerate(sv.rt.p.train(site, files)):
            h = sv.load(site, i, meta['files'])
            for mode in sv.MODES:
                examples0, tally = examples(w, h, mode)
                if examples0 is not None:
                    train.append(examples0)
                counts[site][mode].update(tally)
        print('Training rows', site, [counts[site][m]['pairs'] for m in sv.MODES], flush=True)
    x, y, w = [np.concatenate(a) for a in zip(*train, strict=True)]
    total = {m: sum((counts[k][m] for k in counts), Counter()) for m in sv.MODES}
    if any(c['marks'] != 4032 for c in total.values()) or len(y) != sum(c['pairs'] for c in total.values()):
        raise ValueError('Missing supervision')
    model = HistGradientBoostingRegressor(random_state=714352, max_iter=140, learning_rate=.07,
             max_leaf_nodes=16, l2_regularization=4., min_samples_leaf=75, early_stopping=False)
    model.fit(x, y, sample_weight=w/w.mean())
    joblib.dump(model, FILE, compress=3)
    if signature != version() or meta != sv.ready():
        raise ValueError('Inputs changed while fitting')
    report = dict(source=signature, sites=counts, total=total, features=x.shape[1], rows=len(y),
                  sklearn=sklearn_version, local_model=digest(FILE))
    dump(HERE/'fit.json', report)
    print(total)


def load():
    meta = jsonfile(HERE/'fit.json')
    if meta['source'] != version() or digest(FILE) != meta['local_model'] or meta['sklearn'] != sklearn_version:
        raise ValueError('Retrain local model')
    return joblib.load(FILE)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        fit()
