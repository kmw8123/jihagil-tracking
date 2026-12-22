"""Evaluation partitions defined without inspecting predicted errors."""
import numpy as np


def partition(d, protocol='day'):
    days, inv, counts = np.unique(d['day'], return_inverse=True, return_counts=True)
    if len(days) < 4:
        raise ValueError('At least four measurement dates required')
    # Whole dates, following chronological order. No point-stratified row shuffling.
    cdf = np.cumsum(counts) / counts.sum()
    a = np.clip(1 + np.argmin(abs(cdf - .65)), 2, len(days)-2)
    b = np.clip(1 + np.argmin(abs(cdf - .80)), a + 1, len(days)-1)
    split = np.select([inv.ravel() < a, inv.ravel() < b], [0, 1], 2)
    if protocol == 'space':
        # Unseen locations on unseen days: only the chosen cells, never their other scans.
        rng = np.random.default_rng(71420)
        cells = np.empty(len(d['points']), int)
        for z in np.unique(d['points'][:, 0]):
            j = rng.permutation(np.flatnonzero(d['points'][:, 0] == z))
            cells[j] = np.minimum((np.arange(len(j)) * 10 // len(j) >= 6).astype(int) +
                                  (np.arange(len(j)) * 10 // len(j) >= 8), 2)
        split[cells[d['pid']] != split] = -1
    elif protocol == 'device':
        dev, count = np.unique(d['device'], return_counts=True)
        if len(dev) < 3:
            raise ValueError('Need three device labels')
        ordered = dev[np.argsort(-count, kind='stable')]
        # This field denotes a product model, not an individual handset.
        split = np.select([d['device']==ordered[1], d['device']==ordered[2]], [2,1], 0)
    elif protocol != 'day':
        raise ValueError('Unknown split')
    ids = [np.flatnonzero(split == n) for n in range(3)]
    if not all(len(x) for x in ids):
        raise ValueError('Empty partition')
    # Keep the evaluation samples fixed. Remove any exact overlap from earlier folds.
    overlaps = []
    for i in (1, 0):
        other = np.concatenate(ids[i+1:])
        hit = np.isin(d['sig'][ids[i]], d['sig'][other])
        overlaps.append(int(hit.sum()))
        ids[i] = ids[i][~hit]
    if not all(len(x) for x in ids):
        raise ValueError('No independent rows')
    for i, a in enumerate(ids):
        for b in ids[i+1:]:
            fields = ('sig','device') if protocol == 'device' else ('sig','day')
            if protocol == 'space':
                fields += ('pid',)
            for name in fields:
                if np.intersect1d(d[name][a],d[name][b]).size:
                    raise ValueError(f'Leakage across {name} groups')
    stats = dict(protocol=protocol, excluded_duplicate_train=overlaps[1],
                 excluded_duplicate_val=overlaps[0])
    for key, ix in zip(['train','val','test'],ids):
        stats[key] = dict(scans=len(ix), days=len(np.unique(d['day'][ix])),
                          points=len(np.unique(d['pid'][ix])),
                          device_labels=len(np.unique(d['device'][ix])))
    stats['test_unseen_point_scans'] = int((~np.isin(d['pid'][ids[2]],d['pid'][ids[0]])).sum())
    return (*ids, stats)
