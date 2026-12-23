"""Instantaneous effect of withholding just this tick's accepted observations."""
from collections import Counter
import numpy as np
from scipy.ndimage import maximum_filter1d
from signal_sequence import history

EPS = 1.e-6
NAMES = ('no_reception', 'clipped', 'hidden', 'equivalent', 'changed')
CHANNELS = ('wifi', 'ble', 'combined')


def classify(received, previous):
    """After attenuation. Previous is the maximum of the other nine half-second bins."""
    if (received.ndim != 2 or received.shape != previous.shape or received.shape[1] < 1
            or not all(np.isfinite(x).all() and (x >= 0.).all() for x in (received, previous))):
        raise ValueError('Expected aligned finite signal levels')
    current = np.maximum(received, previous)
    before = np.maximum(previous-5., 0.)
    after = np.maximum(current-5., 0.)
    old = history.unit(before**1.4)*4.
    now = history.unit(after**1.4)*4.
    code = np.zeros(len(current), np.uint8)
    code[received.max(1) > 0.] = 1
    code[received.max(1) > 5.] = 2
    code[(after > before).any(1)] = 3
    code[abs(now-old).max(1) > EPS] = 4
    return code, current


def analyze(w, keys):
    """Input is the full receiver's filtered stream. No location or label arguments."""
    t = w['t']
    when = w['time']
    if (len(keys) != 2 or not len(t) or t.ndim != 1 or not np.isfinite(t).all()
            or not np.allclose(np.diff(t), .5, atol=1.e-6, rtol=0.) or when.ndim != 1
            or any(w[k].shape != when.shape or not np.isfinite(w[k]).all() for k in history.PACKET)
            or not np.isin(w['kind'], (0, 1)).all() or (np.diff(when) < 0.).any()
            or (when <= t[0]-.5).any() or (when > t[-1]).any()
            or (w['age'] < 0.).any() or (w['age'] > 5.).any() or (w['db'] <= -104.).any()):
        raise ValueError('Expected the registered full receiver stream')
    original = history.streams(w, 'full', keys)
    result = []
    for k, ids in enumerate(keys):
        use = w['kind'] == k
        src = w['source'][use]
        if not np.isin(src, ids).all() or len(ids) != len(np.unique(ids)):
            raise ValueError('Unregistered transmitter or duplicate key')
        raw = np.zeros_like(original[k])
        if len(src):
            order = ids.argsort()
            col = order[np.searchsorted(ids[order], src)]
            row = t.searchsorted(when[use])
            strength = (104.+w['db'][use])*np.exp(-w['age'][use]/12.)
            np.maximum.at(raw, (row, col), strength)
        previous = np.zeros_like(raw)
        # A nine-slot maximum up to t-1 leaves t out, without shifting the left boundary.
        previous[1:] = maximum_filter1d(raw, 9, axis=0, origin=4, mode='constant')[:-1]
        code, current = classify(raw, previous)
        np.testing.assert_array_equal(current, original[k])
        result.append(code)
    # The two kinds are normalized independently, so a change in either one suffices.
    return np.stack([*result, np.maximum(*result)])


def counts(code):
    if code.shape[0] != 3 or code.ndim != 2 or not np.isin(code, range(5)).all():
        raise ValueError('Unknown reception class')
    return Counter({ch+'_'+key: int((a == k).sum()) for ch, a in zip(CHANNELS, code, strict=True)
                    for k, key in enumerate(NAMES)})
