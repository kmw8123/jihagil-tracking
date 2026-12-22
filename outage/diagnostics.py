"""Retrospective decomposition of four already-scored UAH fused displays.

The signed allocation is Shapley attribution of horizontal endpoint error
in metres. From the perfect segment, independently replace its initial
position, chord length and bearing with their estimated counterparts.
Average the three incremental errors over all six replacement orders.
Negative terms indicate cancellation, not proof of physical causation.
No path between checkpoints is assumed. No estimate is corrected here.
"""
from itertools import permutations
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
LOGS = (3, 5, 7, 8)
SPANS = (1, 3)
FACTORS = ('start', 'length', 'bearing')


def decompose(initial, truth, predicted):
    """Complex metre vectors: initial estimate minus truth, then two chords."""
    initial, truth, predicted = np.broadcast_arrays(
        *[np.asarray(a, complex) for a in (initial, truth, predicted)])
    if not all(np.isfinite(x).all() for x in (initial, truth, predicted)):
        raise ValueError('Only finite displacements can be decomposed')
    d, p = abs(truth), abs(predicted)
    # Angle is undefined for a stationary endpoint. Give its entire chord
    # mismatch to length by reusing the other direction in counterfactuals.
    u = np.divide(truth, d, out=np.ones_like(truth), where=d > 0.)
    v = np.divide(predicted, p, out=u.copy(), where=p > 0.)
    u = np.where(d > 0., u, v)
    costs = [abs((initial if mask & 1 else 0.) +
                 (p if mask & 2 else d)*(v if mask & 4 else u)-truth)
             for mask in range(8)]
    terms = np.zeros((3, *initial.shape))
    for order in permutations(range(3)):
        mask = 0
        for i in order:
            added = mask | (1 << i)
            terms[i] += (costs[added]-costs[mask])/6.
            mask = added
    error = abs(initial+predicted-truth)
    np.testing.assert_allclose(terms.sum(axis=0), error, atol=1.e-9, rtol=0.)
    # Independent exact squared-distance identity, including the interaction
    # between carried error and local correction. Lengths are chord lengths.
    radial = (p-d)**2
    angular = p*d*abs(v-u)**2
    cross = 2.*(initial*(predicted-truth).conj()).real
    np.testing.assert_allclose(abs(initial)**2+radial+angular+cross, error**2,
                               atol=1.e-8, rtol=1.e-10)
    return dict(start=abs(initial), end=error, chord=d, bias=p-d, residual=abs(predicted-truth),
                length2=radial, bearing2=angular, interaction=cross,
                angle=np.where((d >= 1.) & (p >= 1.), abs(np.angle(v*u.conj(), deg=True)), np.nan),
                **{k+'_term': value for k, value in zip(FACTORS, terms, strict=True)})


def ages(seconds):
    """Endpoint scan receipt age. Never seen is part of the older-than-15s bin."""
    seconds = np.asarray(seconds, float)
    if np.isnan(seconds).any() or (seconds < 0.).any():
        raise ValueError('Invalid receipt ages')
    return dict(all=np.ones(seconds.shape, bool), recent_5=seconds <= 5.,
                age_5_15=(seconds > 5.) & (seconds <= 15.), older_15=seconds > 15.)


def intervals(q, floor, truth, fused, integrated, elapsed, span):
    """Same measured floor throughout a pair, including intervening markers."""
    if span not in SPANS:
        raise ValueError('Unknown diagnostic interval')
    steps = np.r_[0, np.cumsum(np.diff(floor) != 0.)]
    left = np.flatnonzero(steps[span:] == steps[:-span])
    right = left+span
    duration = q[right]-q[left]
    if (duration < 0.).any():
        raise ValueError('Reversed marker times')
    initial = fused[left]-truth[left]
    actual = truth[right]-truth[left]
    # A new old-scan episode begins after a recent marker or a new receipt.
    # Onset here means the first *observed endpoint* in a drought, not the
    # unmeasured physical position at the instant reception ceased.
    data = dict(age=elapsed[right], duration=duration, no_scan=elapsed[right] >= duration,
                onset=(elapsed[right] > 15.) & ((elapsed[left] <= 15.) |
                                                (elapsed[right] < duration) | (left == 0)))
    for name, points in (('fused', fused), ('imu', integrated)):
        terms = decompose(initial, actual, points[right]-points[left])
        data.update({name+'_'+k: value for k, value in terms.items()})
    return data


def _average(values):
    return round(float(np.mean(values)), 4) if len(values) else None


def summarize(data, mask):
    """IMU comparison starts at the same fused estimate, never at true onset."""
    def column(k):
        return data[k][mask]

    start, end = column('fused_start'), column('fused_end')
    out = dict(n=len(start), no_scan_between=int(column('no_scan').sum()),
               none_yet=int(np.isinf(column('age')).sum()),
               mean_seconds=_average(column('duration')), mean_chord_m=_average(column('fused_chord')),
               start_mae_m=_average(start), initial_outside5=int((start > 5.).sum()),
               new_miss=int(((start <= 5.) & (end > 5.)).sum()),
               still_outside=int(((start > 5.) & (end > 5.)).sum()),
               recovered=int(((start > 5.) & (end <= 5.)).sum()))
    for name in ('fused', 'imu'):
        def get(k):
            return column(name+'_'+k)
        angle = get('angle')
        angle = angle[np.isfinite(angle)]
        out[name] = dict(
            endpoint_mae_m=_average(get('end')), endpoint_within5=int((get('end') <= 5.).sum()),
            displacement_mae_m=_average(get('residual')), length_bias_m=_average(get('bias')),
            length_mae_m=_average(abs(get('bias'))), heading_n=len(angle),
            heading_mae_deg=_average(angle), heading_over45=int((angle > 45.).sum()),
            contribution_m={k: _average(get(k+'_term')) for k in FACTORS},
            mse_m2=dict(start=_average(start**2), length=_average(get('length2')),
                        bearing=_average(get('bearing2')), interaction=_average(get('interaction')),
                        endpoint=_average(get('end')**2)))
    return out


def marker_series(t, view, velocity, recency, y, truth):
    """Latest received half-second estimates at measured times, no interpolation."""
    q = y[:, 0]
    k = np.searchsorted(t, q[1:], side='right')-1
    if ((k < 0).any() or (q[1:]-t[k] > .501).any() or
            not np.isfinite(view[k]).all() or np.any(np.diff(q) < 0.)):
        raise ValueError('Expected complete scored UAH outputs')
    elapsed = np.r_[np.inf, recency[k]+(q[1:]-t[k])]
    fused = np.r_[truth[0], view[k, 0]+1j*view[k, 1]]
    accumulated = np.r_[0j, np.cumsum(velocity)[k]]
    return [intervals(q, y[:, 3], truth, fused, accumulated, elapsed, n)
            for n in SPANS], elapsed[1:]


def aggregate(parts):
    values = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    masks = ages(values['age'])
    masks.update(first_old=values['onset'], continuing_old=masks['older_15'] & ~values['onset'])
    return {name: summarize(values, mask) for name, mask in masks.items()}


def main():
    from tracking.train import xy
    from uah_trial import score, release, sensitivity, survey as sv
    from . import cache

    if set(release.ASSIGNMENT) != set(LOGS) or set(cache.REG) != set(LOGS):
        raise ValueError('Only four published UAH recordings are permitted')
    items, token, stamp = score.forecasts()
    control = sv.train.jsonfile(sv.HERE/'result.json')
    if (set(items) != set(LOGS) or token != control['seal'] or stamp != control['commitment']
            or sv.train.jsonfile(cache.LOCAL/'cache.json')['stamp'] != stamp):
        raise ValueError('Different trial or cache')
    inputs = {}
    for i in LOGS:
        t, start, origin, views = items[i]
        a, imu, events = cache.load(i)
        for key, value in (('t', t), ('start', start), ('origin', origin)):
            np.testing.assert_array_equal(a[key], value)
        inputs[i] = t, start, origin, views['fused'], imu['v'], sensitivity.age(t, events)

    parts = {n: [] for n in SPANS}
    errors, seconds = [], []
    with sv.data() as archive:
        for i, (t, start, origin, view, velocity, recency) in inputs.items():
            with archive.open(release.names(i)[1]) as f:
                y = np.array([release.parse(line, origin) for line in f if line.strip()])
            if len(y) != release.ASSIGNMENT[i][2] or not np.array_equal(y[0], start):
                raise ValueError('Unexpected UAH marker count or initial position')
            points = xy(y, origin)
            rows, elapsed = marker_series(t, view, velocity, recency, y, points[:, 0]+1j*points[:, 1])
            for span, row in zip(SPANS, rows, strict=True):
                parts[span].append(row)
            errors.append(score.compare.evaluate(t, view, y, origin))
            seconds.append(elapsed)
    errors = np.vstack(errors)
    if len(errors) != 210 or score.compare.tables(errors) != control['scores']['fused']:
        raise ValueError('Failed to reproduce the frozen UAH comparator')
    endpoint = {k: dict(n=int(m.sum()), joint5=int(score.compare.success(errors[m]).sum()),
                        same_floor=int(errors[m, 1].sum()), changed=int(errors[m, 2].sum()))
                for k, m in ages(np.concatenate(seconds)).items()}
    hashes = {k: sv.train.digest(HERE.parent/k) for k in (
        'outage/diagnostics.py', 'outage/cache.py', 'uah_trial/sensitivity.py',
        'uah_trial/score.py', 'uah_trial/result.json', 'tracking/train.py')}
    report = dict(source=hashes, seal=token, commitment=stamp, recordings=len(items),
                  endpoint=endpoint, adjacent=aggregate(parts[1]), three_intervals=aggregate(parts[3]))
    sv.train.dump(HERE/'diagnostics.json', report)


if __name__ == '__main__':
    main()
