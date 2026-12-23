"""Add a candidate, otherwise keep history_rank.train's examples, labels and parameters."""
from collections import Counter
import numpy as np
import joblib
from sklearn import __version__ as sklearn_version
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from history_rank import survey as sv, estimator as est
from signal_match.motion import motion_file
from tracking.train import xy
from . import HERE, SITES, MODES, read, save, digest, check, source
from .features import evidence

LOCAL=sv.OUT.parent/'prior-option-01'
MODEL=LOCAL/'rank.joblib'


def examples(w, history, mode, prior):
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
    args = (s, view, v, z, q, mode == 'research', ticks)
    options, x, valid = evidence(*args, prior)
    for original, new in zip(est.evidence(*args), (options, x, valid), strict=True):
        np.testing.assert_array_equal(original, new[:, :-1])
    stats.update(extra=int(valid[:, -1].sum()), prior_ticks=int((valid[:, -1] & (step==0)).sum()))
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



def start(site,i,w,h):
    with np.load(motion_file(site,i),allow_pickle=False) as raw:
        np.testing.assert_array_equal(h['t'],raw['t'])
        np.testing.assert_array_equal(h['t'],w['t'])
        coords=xy(w['mark'],raw['origin'])
        np.testing.assert_allclose(coords[:,0]+1j*coords[:,1],w['z'],rtol=0.,atol=1.e-7)
        return raw['prior']


def fit():
    src=source()
    check(not LOCAL.resolve().is_relative_to(HERE.parent) and not LOCAL.is_symlink(),'External storage')
    meta=sv.ready()
    check(meta==dict(files=meta['files'],**read('../history_rank/survey')),'Changed survey')
    files=sv.rt.p.ready()
    controls=read('../history_rank/fit')
    data=[]
    total={m:Counter() for m in MODES}
    check(SITES==tuple(sv.SITES) and MODES==sv.MODES,'Changed order')
    for site in SITES:
        for i,w in enumerate(sv.rt.p.train(site, files)):
            h=sv.load(site,i,meta['files'])
            prior=start(site,i,w,h)
            for m in MODES:
                values,tally=examples(w,h,m,prior)
                if values is not None:
                    data.append(values)
                total[m].update(tally)
        print('training',site,flush=True)
    x,y,weights=[np.concatenate(a) for a in zip(*data,strict=True)]
    del data
    for m in MODES:
        q=total[m]
        ref=controls['total'][m]
        check(all(q[k]==ref[k] for k in ('marks','eligible','pass5'))
              and q['pairs']-q['extra']==ref['pairs'] and q['exact']-q['prior_ticks']==ref['exact'],
              'Changed control training data')
    check(len(y)==sum(q['pairs'] for q in total.values()) and x.shape==(len(y),64),'Training shape')
    model=HistGradientBoostingRegressor(
        random_state=714352, max_iter=140, learning_rate=.07, max_leaf_nodes=16,
        l2_regularization=4., min_samples_leaf=75, early_stopping=False)
    model.fit(x,y,sample_weight=weights/weights.mean())
    check(meta==sv.ready() and src==source(),'Source changed')
    LOCAL.mkdir(exist_ok=True)
    if MODEL.exists():
        import io,hashlib
        buf=io.BytesIO()
        joblib.dump(model,buf,compress=3)
        check(hashlib.sha256(buf.getvalue()).hexdigest()==digest(MODEL),'Stored model differs')
    else:
        joblib.dump(model,MODEL,compress=3)
    save('training',dict(source=src,local_model=digest(MODEL),total=total,rows=len(y),
         features=x.shape[1],sklearn=sklearn_version))
    print(total,flush=True)


def load():
    ref=read('training')
    check(ref['source']==source() and digest(MODEL)==ref['local_model']
          and ref['sklearn']==sklearn_version,'Inconsistent local model')
    return joblib.load(MODEL)


if __name__=='__main__':
    with threadpool_limits(limits=1):
        fit()
