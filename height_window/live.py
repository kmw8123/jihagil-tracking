"""Adapter for streams where a candidate may arrive after a pressure gap.

The frozen replay builds its candidates from the same finite pressure row. A
live join need not have that property. Never replace a missing observation.
"""
import numpy as np
from . import arrival
from .model import require


def early(row, probability, cut):
    base = np.asarray(row['base'], dtype=float)
    ix = np.asarray(row['ix'])
    target = np.asarray(row['target'], dtype=float)
    p = np.asarray(probability, dtype=float)
    require(base.ndim == 1 and ix.ndim == 1 and ix.dtype.kind in 'iu'
            and target.shape == p.shape == ix.shape, 'Candidate dimensions')
    require(np.all((ix >= 0) & (ix < len(base))) and np.all(ix[1:] > ix[:-1]),
            'Delayed, duplicate or invalid observation index')
    safe = (np.isfinite(base[ix]) & np.isfinite(target) & np.isfinite(p)
            & (p >= 0.) & (p <= 1.) & (base[ix] != target))
    return arrival.early(dict(base=base, ix=ix[safe], target=target[safe]), p[safe], cut)


def replay():
    """Check real pressure stream equivalence and reject invalid candidates."""
    from . import arrival_eval
    from .model import HERE, read, stamp, save
    lock = read(HERE / 'arrival-lock.json')
    for name, h in lock['inputs'].items():
        require(stamp(HERE / name) == h, 'Source changed')
    raw = read(HERE / 'arrival.json')
    require(raw['freeze'] == stamp(HERE / 'arrival-lock.json'), 'Lock')
    model, meta = arrival.train()
    require(meta == lock['fit'], 'Classifier or training-only choice changed')
    counts = dict(candidates=0, requests=0, replayCalls=0)
    frozen = arrival.early

    def verify(row, probability, cut):
        # The original evaluation calls arrival.early for full and prefix replay.
        expected, events = frozen(row, probability, cut)
        actual, matched = early(row, probability, cut)
        np.testing.assert_array_equal(expected, actual)
        require(events == matched, 'Activation difference')
        counts['candidates'] += len(probability)
        counts['requests'] += len(matched)
        counts['replayCalls'] += 1
        return actual, matched

    from types import SimpleNamespace
    from unittest.mock import patch
    adapter = SimpleNamespace(observations=arrival.observations, prob=arrival.prob,
                              early=verify, followup=arrival.followup)
    with patch.object(arrival_eval, 'arrival', adapter):
        forecasts, followup = arrival_eval.forecast(model, meta['chosen'])
    results, accepted = arrival_eval.evaluate(forecasts)
    require(results == raw['ipin'] and followup == raw['followup']
            and accepted == raw['accepted'], 'Score mismatch')
    save('live.json', dict(source=stamp(HERE / 'live.py'), original=stamp(HERE / 'arrival.json'),
                           callsIncludingPrefixesAndControls=counts, fieldVerified=False))
    print(counts)


if __name__ == '__main__':
    replay()
