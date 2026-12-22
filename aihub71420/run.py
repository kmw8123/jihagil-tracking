"""Train a point matcher, choose on validation only, then compare the same held-out rows."""
import argparse
from collections import defaultdict
import hashlib
import json

import joblib
import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

from .importer import ROOT, PREFIX
from .model import Signals, train, predict
from .paired import report
from .split import partition


def run_batch(model, atlas, s, ids):
    blocks = defaultdict(list)
    for start in range(0, len(ids), 256):
        for method, pred in predict(model, atlas, s.take(ids[start:start+256])).items():
            blocks[method].append(pred)
    return {k: np.vstack(v) for k,v in blocks.items()}


def select(validation):
    options = ('local', 'sharp', 'fusion')
    def score(k):
        m = validation['models'][k]
        return (m['5m']['hits'], m['3m']['hits'])
    return max(options, key=score)


def compact(metrics):
    return {k:[round(m['3m']['pct'],2),round(m['5m']['pct'],2),m['unresolved']]
            for k,m in metrics['models'].items()}


def center_only(points, n):
    """Signal-free control for small test footprints, with no access to query labels."""
    zones, counts = np.unique(points[:, 0], return_counts=True)
    center = points[points[:, 0] == zones[counts.argmax()]].mean(axis=0)
    return np.broadcast_to(center, (n, 3)).copy()


def diagnostics(truth, results):
    out = {}
    for key, pred in results.items():
        same = pred[:, 0] == truth[:, 0]
        dist = np.linalg.norm(truth[same, 1:] - pred[same, 1:], axis=1)
        out[key] = {'within_1m_pct': float(100.*(dist<=1.).sum()/len(truth)),
                    'within_zone_median_m': float(np.median(dist)) if len(dist) else None,
                    'within_zone_n': int(len(dist))}
    return out


def evaluate(site, protocol):
    source = ROOT / f'{site}.npz'
    d = dict(np.load(source,allow_pickle=False))
    s = Signals.read(d)
    tr, va, te, audit = partition(d, protocol)
    print(site, audit, flush=True)
    schema = json.loads((ROOT / f'{site}-schema.json').read_text('utf8'))
    # Local X/Y are interpreted as the guide's nominal 1 m grid. Never connect zones.
    model, atlas = train(s,d,tr)
    validation = report(d['points'][d['pid'][va]],run_batch(model,atlas,s,va),d['day'][va])
    chosen = select(validation)
    print('val', compact(validation), 'selected', chosen, flush=True)
    prefix = ROOT / f'{site}-{protocol}'
    weightfile = prefix.with_suffix('.joblib')
    slots = np.union1d(atlas['slots'], atlas['rslots'])
    # Store only training slots and pseudonyms. This bundle is for local use.
    radio = dict(salt=d['salt'].tobytes(),index=slots,hashes=d['ap_digest'][slots])
    joblib.dump(dict(model=model,atlas=atlas,chosen=chosen,radio=radio),weightfile,compress=3)
    test = run_batch(model,atlas,s,te)
    selected = {k:test[k] for k in ('cosine','frozen')}
    selected['adapted'] = test[chosen]
    selected['no_signal_center'] = center_only(atlas['xy'], len(te))
    metrics = report(d['points'][d['pid'][te]],selected,d['day'][te])
    print('test', compact(metrics),flush=True)
    result = dict(schema=schema,split=audit,validation=validation,selected=chosen,test=metrics,
                  diagnostic=diagnostics(d['points'][d['pid'][te]],selected),
                  grid='NIA 71420 nominal 1m; same zone mandatory',floor=None,walking=None,
                  versions={'numpy':np.__version__,'sklearn':sklearn.__version__},
                  weights_sha256=hashlib.sha256(weightfile.read_bytes()).hexdigest())
    prefix.with_suffix('.json').write_text(json.dumps(result, indent=2,allow_nan=False), 'utf8')
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('site',choices=PREFIX)
    parser.add_argument('protocol',choices=['day','space','device'],nargs='+')
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for protocol in args.protocol:
            evaluate(args.site,protocol)
