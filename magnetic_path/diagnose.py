"""Marker-only diagnostics for a frozen four-candidate comparison.

These counts cannot be used as online features. Every gain, loss and risk is
counted once per marker regardless of how many candidates meet the condition.
"""
import numpy as np


def _array(name, value, shape, *, flags=False):
    if np.ma.isMaskedArray(value) and np.ma.is_masked(value):
        raise ValueError(f'{name} contains masked values')
    x = np.asarray(value)
    if x.ndim != len(shape) or any(k is not None and d != k for d,k in zip(x.shape, shape)):
        raise ValueError(f'{name} must have shape {shape}')
    if flags:
        if x.dtype.kind != 'b':
            raise ValueError(f'{name} must contain booleans')
    elif x.dtype.kind not in 'iuf' or np.isnan(x).any() or (x < 0).any():
        raise ValueError(f'{name} must contain nonnegative metre errors or positive infinity')
    return x


def _check(ok):
    if not ok:
        raise ValueError('Inconsistent marker totals')


def _counts(masks, select):
    row = {key: int(np.count_nonzero(select & mask)) for key,mask in masks.items()}
    correct = row['before']
    missed = row['same'] - correct
    _check(0 <= correct <= row['same'] <= row['n'])
    _check(0 <= row['gain'] <= missed and 0 <= row['loss'] <= correct)
    _check(0 <= row['instant_gain'] <= missed and 0 <= row['instant_loss'] <= correct)
    _check(row['after'] == correct + row['gain'] - row['loss'])
    _check(row['instant'] == correct + row['instant_gain'] - row['instant_loss'])
    _check(row['gain'] == row['kept_gain'] + row['other_gain'])
    _check(row['kept_gain'] <= row['instant_gain'] and
           row['other_gain'] <= missed - row['instant_gain'])
    _check(row['instant_gain'] - row['kept_gain'] <= row['lost_in_display']
           <= min(row['instant'], row['same'] - row['after']))
    _check(row['exposed'] <= correct and row['reverse_only'] <= row['possible'])
    _check(row['possible'] - row['new_only'] == row['coast_possible'] - row['coast_only'] >= 0)
    _check(row['possible'] + row['coast_only'] <= missed)
    return row


def summarize(previous, final, instant, options, valid, reverse, coast, multi):
    """Return JSON-safe counts for all, multi-level and single-level markers.

    Scalar errors and the multi-level flag have shape (n,). Candidate errors
    and flags have shape (n, 4). Supply +inf for missing or wrong-floor errors.
    A nonfinite previous error contributes only to n. Validity applies only
    to the new candidates. An absent coast candidate is represented by +inf.

    Recovery means the prior estimate missed and a candidate hits. Exposure
    means at least one valid proposal misses a previously correct marker.
    Kept and other gains split final gains by whether instant also hit. A
    residual display correction can help even when no current proposal hits.
    """
    previous = _array('previous', previous, (None,))
    n = len(previous)
    final = _array('final', final, (n,))
    instant = _array('instant', instant, (n,))
    options = _array('options', options, (n,4))
    coast = _array('coast', coast, (n,4))
    valid = _array('valid', valid, (n,4), flags=True)
    reverse = _array('reverse', reverse, (n,4), flags=True)
    multi = _array('multi', multi, (n,), flags=True)
    groups = {'all': np.ones(n, dtype=bool), 'multi': multi, 'single': ~multi}
    out = {k: {} for k in groups}
    same = np.isfinite(previous)
    for radius in (3,5):
        before = same & (previous <= radius)
        missed = same & ~before
        after = same & (final <= radius)
        direct = same & (instant <= radius)
        hits = valid & (options <= radius)
        possible = missed & hits.any(axis=1)
        old = missed & (coast <= radius).any(axis=1)
        gain = missed & after
        masks = dict(
            n=groups['all'], same=same, before=before, after=after, instant=direct,
            gain=gain, loss=before & ~after, possible=possible,
            reverse_only=possible & ~(hits & ~reverse).any(axis=1),
            coast_possible=old, new_only=possible & ~old, coast_only=old & ~possible,
            exposed=before & (valid & ~hits).any(axis=1),
            instant_gain=missed & direct, instant_loss=before & ~direct,
            kept_gain=gain & direct, other_gain=gain & ~direct,
            lost_in_display=direct & ~after)
        key = str(radius)
        for label, selection in groups.items():
            out[label][key] = _counts(masks, selection)
        total = out['all'][key]
        _check(total['n'] == n and all(total[k] == out['multi'][key][k] +
                                       out['single'][key][k] for k in total))
    for part in out.values():
        _check(all(part['3'][k] == part['5'][k] for k in ('n','same')))
        _check(all(part['3'][k] <= part['5'][k] for k in ('before','after','instant')))
    return out
