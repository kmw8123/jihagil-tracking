"""Coverage and false confidence, evaluated only after building the prior."""
import numpy as np
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score
from tracking.train import xy
from field16 import prepare, predict, assessment, model, memory
from . import HERE, sv, stamps, guard


def index_points(points, floor):
    return np.c_[points.real, points.imag, floor*1000.]


def observe(i, label, bank):
    a = prepare.load(i)
    _, _, t, origin, y = label
    np.testing.assert_array_equal(origin, a['origin'])
    np.testing.assert_array_equal(t, a['t'])
    level = a['none'][:, 2]
    v = a['velocity']
    d = predict.load(i)
    p = d['field_p']
    peaks = memory.clusters(d['field_z'], p, np.zeros_like(p))
    loc, weight = memory.consensus(*peaks, level, v)
    tree = cKDTree(index_points(bank.z, bank.floor))
    atlas = guard.atlas(bank)
    evidence = []
    for mode in ['full', 'sparse', 'none']:
        view = a[mode]
        pos = view[:, 0]+1j*view[:, 1]
        D, C = guard.support(atlas, view, v, loc, weight)
        evidence.extend([tree.query(index_points(pos, level))[0], D, C])
    # Retrospective information starts here. None of it enters the tracker.
    k = t.searchsorted(y[1:, 0], side='right')-1
    if k.min() < 0 or np.any(y[1:, 0]-t[k] > .501):
        raise ValueError('Position is unavailable at a marker')
    x = xy(y[1:], origin)
    z = x[:, 0]+1j*x[:, 1]
    dist = tree.query(index_points(z, y[1:, 3]))[0]
    good = (y[1:, 3] == level[k]) & (abs(loc[k]-z) <= 5.)
    return np.column_stack([dist, weight[k], good, *(u[k] for u in evidence)])


def summarize(data):
    dist, weight, good = data[:, :3].T
    present = dist < 500.
    near = dist <= 5.
    high = weight > .12
    cells = {}
    for key, take in [('near', near), ('outside', ~near & present), ('absent', ~present)]:
        cells[key] = dict(n=int(take.sum()), active=int((take & high).sum()),
                          good=int((take & high & (good == 1.)).sum()),
                          median=float(np.median(weight[take])) if take.any() else None)
    quality = {}
    for i, name in enumerate(['full', 'sparse', 'none']):
        prior, history, gap = data[:, 3+3*i:6+3*i].T
        def auc(score):
            return round(float(roc_auc_score(near[present], -score[present])), 5)
        def counts(is_close):
            mask = present & high & is_close
            return dict(active=int(mask.sum()), good=int(good[mask].sum()))
        quality[name] = dict(prior_auc=auc(prior), recent_auc=auc(history),
                        near=counts(prior <= 5.), far=counts(prior > 5.),
                        agree=counts(gap <= 12.), disagree=counts(gap > 12.))
    return dict(cells=cells, coverage=quality)


def group(name):
    labels = assessment.labels(name)
    banks = {}
    data = []
    for i, row in labels.items():
        omit = i[0] if name == 'development' else None
        if omit not in banks:
            banks[omit] = model.build(omit, row[3])[1]
        data.append(observe(i, row, banks[omit]))
    result = summarize(np.vstack(data))
    print(name, result, flush=True)
    return result


if __name__ == '__main__':
    src = stamps('diagnose.py guard.py ../field16/assessment.py ../field16/prepare.py '
                 '../field16/model.py ../field16/predict.py ../field16/memory.py')
    info = {g: group(g) for g in ('development', 'regression')}
    if src != stamps(' '.join(src)):
        raise ValueError('Source changed')
    sv.train.dump(HERE/'diagnosis.json', dict(source=src, **info))
