"""같은 정적 측정 표본에서 구역과 수평 위치를 짝지어 비교한다.

구역은 층과 별개다. 모집단은 입력된 모든 측정 행이며 날짜를 복원추출할
때도 그 날짜의 행을 통째로 포함한다. 개별 날짜와 좌표는 출력하지 않는다.
"""
from collections.abc import Mapping

import numpy as np


_MIN_DAYS = 10
_DRAWS = 4000
_SEED = 71420
_METRICS = ('zone', '3m', '5m')


def _coordinates(a, shape=None):
    a = np.asarray(a)
    if (a.ndim != 2 or not len(a) or a.shape[1] != 3 or a.dtype.kind not in 'iuf'
            or (shape is not None and a.shape != shape)):
        raise ValueError('Expected aligned nonempty numeric arrays [zone, x_m, y_m]')
    return a.astype(np.float64, copy=False)


def _bootstrap(sizes, counts, base):
    """Resample dates jointly for all models. Keep the readout observation-weighted."""
    rng = np.random.default_rng(_SEED)
    days = len(sizes)
    hits = np.empty((_DRAWS, *counts.shape[1:]), dtype=np.int64)
    n = np.empty((_DRAWS, 1, 1), dtype=np.int64)
    # Bound temporary memory even when sample dates are numerous.
    batch = max(1, min(256, 1_000_000 // counts.size))
    for start in range(0, _DRAWS, batch):
        stop = min(start + batch, _DRAWS)
        sampled = rng.integers(days, size=(stop - start, days))
        n[start:stop, 0, 0] = sizes[sampled].sum(axis=1)
        hits[start:stop] = counts[sampled].sum(axis=1)
    delta = hits - hits[:, base:base + 1]
    return tuple(np.percentile(100. * x / n, [2.5, 97.5], axis=0) for x in (hits, delta))


def report(truth, predictions, groups, baseline='frozen') -> dict:
    """Compare aligned (n, 3) [zone ID, X, Y] arrays with verified metre coordinates.

    Each row has one integer measurement date in groups. Any NaN in a prediction
    makes that row unresolved for all three metrics. All denominators include it.
    pct is on a 0–100 scale, delta_pp is in percentage points vs baseline. With
    at least ten dates, paired date-cluster percentile intervals are included.
    These are snapshot comparisons, not floor or walking-trajectory estimates.
    """
    truth = _coordinates(truth)
    n = len(truth)
    if not np.isfinite(truth).all():
        raise ValueError('Missing truth is not an evaluable reference')
    if (not isinstance(predictions, Mapping) or not isinstance(baseline, str)
            or baseline not in predictions
            or any(not isinstance(k, str) or not k for k in predictions)):
        raise ValueError('Predictions need nonempty model names and a baseline')
    groups = np.asarray(groups)
    if groups.shape != (n,) or groups.dtype.kind not in 'iu':
        raise ValueError('Expected one integer date per measurement')
    _, day, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    days = len(sizes)
    names = list(predictions)
    base = names.index(baseline)
    counts = np.empty((days, len(names), len(_METRICS)), dtype=np.int64)
    models = {}
    for j in [base] + [i for i in range(len(names)) if i != base]:
        name = names[j]
        pred = _coordinates(predictions[name], truth.shape)
        if np.isinf(pred).any():
            raise ValueError('Use NaN for unresolved predictions')
        valid = np.isfinite(pred).all(axis=1)
        zone = valid & (pred[:, 0] == truth[:, 0])
        distance = np.hypot(pred[:, 1] - truth[:, 1], pred[:, 2] - truth[:, 2])
        flags = (zone, zone & (distance <= 3.), zone & (distance <= 5.))
        if j == base:
            reference = flags
        entry = {'unresolved': int((~valid).sum())}
        for k, metric in enumerate(_METRICS):
            hit, old = flags[k], reference[k]
            counts[:, j, k] = np.bincount(day[hit], minlength=days)
            hits = int(hit.sum())
            gained = int((hit & ~old).sum())
            lost = int((old & ~hit).sum())
            entry[metric] = dict(n=n, hits=hits, pct=100. * hits / n,
                                 delta_pp=100. * (gained - lost) / n,
                                 gained=gained, lost=lost)
        models[name] = entry
    if days >= _MIN_DAYS:
        pct, delta = _bootstrap(sizes, counts, base)
        for j, name in enumerate(names):
            for k, metric in enumerate(_METRICS):
                entry = models[name][metric]
                entry['pct_ci95'] = pct[:, j, k].tolist()
                entry['delta_pp_ci95'] = delta[:, j, k].tolist()
    return dict(n=n, days=days, baseline=baseline, models=models)
