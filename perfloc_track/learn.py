"""Fit on real IPIN training walks only. Store numeric trees and a training receipt."""
from collections import Counter
from pathlib import Path
import hashlib
import json

import numpy as np
from threadpoolctl import threadpool_limits
from floorflow import train
from . import arrival

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def version():
    return {k: digest(ROOT/k) for k in ('perfloc_track/ARRIVAL.md', 'perfloc_track/arrival.py',
            'perfloc_track/learn.py', 'floorflow/train.py', 'floorflow/model.py')}


def examples():
    x, y = [], []
    counts = {}
    fingerprint = hashlib.sha256()
    for site, reference, obs in train.data('train'):
        stats = counts.setdefault(site, Counter())
        values, valid = arrival.features(obs)
        ix, ok = arrival.index(obs['t'], reference[1:, 0])
        ok[ok] &= valid[ix[ok]]
        target = np.sign(np.diff(reference[:, 3])).astype(int)
        x.append(values[ix[ok]])
        y.append(target[ok])
        stats.update(walks=1, with_pressure=int(ok.any()), marks=len(ix), used=int(ok.sum()),
                     down=int((y[-1] < 0).sum()), flat=int((y[-1] == 0).sum()),
                     up=int((y[-1] > 0).sum()))
        fingerprint.update(site.encode('ascii'))
        fingerprint.update(x[-1].astype('<f8').tobytes())
        fingerprint.update(y[-1].astype('i1').tobytes())
    if sum(a['walks'] for a in counts.values()) != 289:
        raise ValueError('Incomplete IPIN training')
    return np.vstack(x), np.concatenate(y), counts, fingerprint.hexdigest()


def main():
    import sklearn
    from sklearn.ensemble import HistGradientBoostingClassifier
    src = version()
    x, y, counts, fingerprint = examples()
    model = HistGradientBoostingClassifier(max_iter=40, max_leaf_nodes=7, learning_rate=.11,
            min_samples_leaf=18, l2_regularization=2., early_stopping=False, random_state=731)
    model.fit(x, y, sample_weight=np.where(y == 0, 1., 2.))
    if model.classes_.tolist() != [-1, 0, 1]:
        raise ValueError('Invalid class order')
    weights = train.export(model)
    np.testing.assert_allclose(model.predict_proba(x), arrival.probabilities(x, weights),
                               rtol=0., atol=1.e-8)
    if src != version():
        raise ValueError('Training code changed')
    dest = HERE/'direction_trees.json'
    dest.write_text(json.dumps(weights, allow_nan=False, separators=(',', ':'))+'\n',
                    encoding='utf8', newline='\n')
    receipt = dict(source=src, weights=digest(dest), samples=fingerprint, counts=counts,
                   sklearn=sklearn.__version__, numpy=np.__version__, features=x.shape[1])
    (HERE/'training.json').write_text(json.dumps(receipt, allow_nan=False, indent=2)+'\n',
                                       encoding='utf8', newline='\n')
    print(x.shape, counts, receipt['weights'], flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
