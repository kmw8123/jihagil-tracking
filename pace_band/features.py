"""Read WU training data only. Keep raw vectors, identities and predictions in memory."""
from collections import Counter
from hashlib import sha256
from zipfile import ZipFile
import numpy as np
from pace_sources import wu as data

CHANNELS = (0, 4, 8, 12)
SOURCES = ('base', 'band', 'amplitude', 'both')


def diagnostics(a, b):
    """Compute unbounded means and wider spectral peak, preserving causal sampling."""
    t, tick = a[:, 0], b.t
    raw = [np.linalg.norm(a[:, k:k + 3], axis=1) - offset
           for k, offset in ((1, 9.81), (4, 0.))]
    right = np.searchsorted(t, tick, side='right')
    means = []
    for v in raw:
        total = np.r_[0., np.cumsum(abs(v))]
        for width in (.5, 1.5):
            left = np.searchsorted(t, tick - width, side='right')
            means.append((total[right] - total[left]) / np.maximum(1, right - left))
    means = np.column_stack(means)
    np.testing.assert_allclose(b.x[:, CHANNELS], np.minimum(means, 5.), atol=1e-9)
    times = tick[:, None] + np.arange(-159, 1)[None, :] / 40
    j = np.searchsorted(t, times, side='right') - 1
    use = (j >= 0) & (times - t[j] < .10)
    signal = np.where(use, raw[0][j], 0.)
    density = np.maximum(1, use.sum(axis=1))
    signal = (signal - (signal.sum(axis=1) / density)[:, None]) * use
    energy = abs(np.fft.rfft(signal * np.hanning(160), n=400, axis=1)) ** 2
    denominator = np.maximum(.01, energy[:, 3:70].sum(axis=1))

    def peak(last):
        band = energy[:, 12:last + 1]
        return np.column_stack(((band.argmax(axis=1) + 12) / 10, band.max(axis=1) / denominator))

    np.testing.assert_allclose(peak(26), b.x[:, 19:21], atol=1e-9)
    return peak(40), means


def features(b, extra, variant):
    if variant not in SOURCES:
        raise ValueError('unsupported feature variant')
    peak, means = extra
    x = b.x.copy()
    if variant in ('band', 'both'):
        x[:, 19:21] = peak
    if variant in ('amplitude', 'both'):
        x[:, CHANNELS] = means
    return x


def training():
    """Yield only anonymous internal groups. No persistent participant keys."""
    data.check(data.wu.ARCHIVE.stat().st_size == data.wu.SIZE, 'archive changed')
    with ZipFile(data.wu.ARCHIVE) as archive:
        chosen = data._selected(archive, 'train')
        n = Counter(row[2] for row in chosen)
        if len(n) != 8 or len(chosen) != 73:
            raise ValueError('unexpected training population')
        groups = {person: [] for person in n}
        h = sha256()
        for idx, key, person, carry, pace in chosen:
            a = data._local_array(archive, idx, key)
            data._update(h, a)
            b = data._batch(a, carry, pace, n[person])
            groups[person].append((b, diagnostics(a, b)))
        data.check(h.hexdigest() == data.LOCK['train'], 'training split digest changed')
    return list(groups.values())
