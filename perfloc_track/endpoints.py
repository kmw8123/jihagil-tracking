"""Score the pretrained endpoint direction trees without giving them endpoint times."""
from collections import defaultdict
import json
import hashlib
import numpy as np
from threadpoolctl import threadpool_limits
from tracking import motion
from perfloc_source import height
from . import arrival, evidence, imu, learn, marks, raw, score

METHODS = ('base', 'learned', 'hybrid', 'rule', 'fallback')

HERE = learn.HERE


def setup():
    info = json.loads((HERE/'training.json').read_text('utf8'))
    path = HERE/'direction_trees.json'
    if info['source'] != learn.version() or info['weights'] != learn.digest(path):
        raise ValueError('Recheck training inputs')
    extra = {k: learn.digest(raw.ROOT/k) for k in ('perfloc_track/endpoints.py', 'perfloc_track/evidence.py',
             'perfloc_track/training.json', 'perfloc_track/direction_trees.json',
             'perfloc_track/imu.py', 'floor_integral/model.py')}
    file = 'floor_integral/weights.npz'
    extra[file] = hashlib.sha256((raw.ROOT/file).read_bytes()).hexdigest()
    return score.version() | learn.version() | extra, json.loads(path.read_text('utf8'))


def nist(channels, launch):
    data = {}
    for k in ('PRES', 'ACCE', 'GYRO'):
        a = channels[k].copy()
        a[:, 0] = (np.rint(a[:, 0]*1000.)-round(launch*1000.))*.001
        data[k] = a
    return motion.encode(data, 0.)


def classify(obs, weights):
    pred = arrival.predict(obs, weights)
    pred['hybrid'] = evidence.combine(obs['p'], pred['learned'])
    pred['rule'] = evidence.combine(obs['p'], pred['base'])
    pred['fallback'] = pred['hybrid'].copy()
    missing = pred['fallback'] == arrival.MISSING
    if missing.any():
        # Sensor input never includes a prior checkpoint or a site identifier.
        pred['fallback'][missing] = imu.predict(obs)[missing]
    return pred


def replay(obs, weights):
    pred = classify(obs, weights)
    n = len(obs['t'])//2
    sub = {k: obs[k][:n + int(k == 'p')] for k in ('X', 'valid', 'p', 'turn', 't')}
    trial = classify(sub, weights)
    for k, v in trial.items():
        np.testing.assert_array_equal(v, pred[k][:n])
    return obs['t'], pred


def summary(entries):
    a = np.vstack(entries)
    y = a[:, 0]
    old = a[:, 1] == y
    table = {}
    for index, k in enumerate(METHODS):
        pred = a[:, index+1]
        if not set(pred) <= {-2, -1, 0, 1}:
            raise ValueError('Bad direction class')
        hit = pred == y
        missing = pred == -2
        confusion = [[int(((y == j) & (pred == i)).sum()) for i in (-1, 0, 1, -2)]
                     for j in (-1, 0, 1)]
        table[k] = dict(n=len(a), correct=int(hit.sum()), missing=int(missing.sum()),
                        changes=int((y != 0).sum()), detected=int((hit & (y != 0)).sum()),
                        unavailable_changes=int((missing & (y != 0)).sum()),
                        gain=int((hit & ~old).sum()), loss=int((~hit & old).sum()),
                        confusion=confusion)
    return table


def run(weights):
    # Stage 1. Every prediction is a stream. No scoring labels read here.
    forecasts = {}
    sources = []
    for site in learn.train.YEARS:
        folder = learn.train.CACHE/site
        for path in sorted((folder/'validation').glob('validation-*.npz')):
            with np.load(folder/'features'/path.name, allow_pickle=False) as f:
                obs = {k: f[k] for k in ('X', 'valid', 't', 'turn', 'p')}
            forecasts[site, path] = replay(obs, weights)
            sources.append((site, path))
    if len(sources) != 48:
        raise ValueError('Wrong IPIN validation split')
    print('Predicted', len(sources), 'IPIN validation recordings', flush=True)
    manifest = raw.ready()
    for task in raw.TASKS:
        for device in raw.DEVICES:
            signals = raw.load(task, device)
            forecasts[task, device] = replay(nist(signals, marks.start(task, device)[0]), weights)
    if manifest != raw.ready() or len(forecasts) != 72:
        raise ValueError('Incomplete forecasts')

    # Stage 2. No access to weights required from this point on.
    rows = defaultdict(list)
    for (task, device), (t, predictions) in forecasts.items():
        if task in raw.TASKS:
            y = marks.labels(task, device)
            group = {'AS4': 'stairs', 'AS5': 'lift'}.get(task, 'level')
            if group == 'level':
                if np.ptp(y[:, 3]) >= .5:
                    raise ValueError('Unexpected variation on level survey')
                b = np.arange(1, len(y))
                target = np.zeros(len(b), dtype=int)
            else:
                a, b = height.spans(y[:, 3])
                target = np.sign(y[b, 3]-y[a, 3]).astype(int)
            q = (np.rint(y[b, 0]*1000.)-round(y[0, 0]*1000.))*.001
        else:
            group = 'ipin'
            with np.load(device, allow_pickle=False) as f:
                y = f['POSI']
            q = y[1:, 0]
            target = np.sign(np.diff(y[:, 3])).astype(int)
        a = np.column_stack([target]+[arrival.collect(t, predictions[k], q) for k in METHODS])
        rows[group].append(a)
        rows[task].append(a)
    return {k: summary(v) for k, v in rows.items()}


def main():
    src, weights = setup()
    results = run(weights)
    if setup()[0] != src:
        raise ValueError('Scoring inputs changed')
    for k in ('ipin', 'stairs', 'lift', 'level'):
        print(k, {name: (r['n'], r['correct'], r['missing'], r['detected'], r['confusion'])
                  for name, r in results[k].items()}, flush=True)
    (HERE/'endpoints.json').write_text(json.dumps(dict(source=src, groups=results),
        allow_nan=False, indent=2)+'\n', encoding='utf8', newline='\n')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
