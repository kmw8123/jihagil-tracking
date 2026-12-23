"""Tyrex training A then paired development B. Writes aggregates only."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits
from carry_vector import experiment as base
from . import model as m

ref = base.ref
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUTPUT = HERE/'results.json'
START = (2, 2, 9, 2)


def version():
    files = ('carry_chord/__init__.py carry_chord/PLAN.md carry_chord/model.py '
             'carry_chord/experiment.py carry_vector/experiment.py carry_vector/metrics.json '
             'carry_evidence/running.py carry_evidence/manifest.json carry_distance/model.py '
             'carry_distance/history.py field_turn/inertial.py tracking/motion.py')
    return {f: ref.digest(ROOT/f) for f in files.split()}


def check_cache(indices):
    cache = Path(os.environ['JIHAGIL_DATA'])/'carry-evidence01'
    if cache.resolve().is_relative_to(ROOT):
        raise ValueError('Private cache required')
    for i in indices:
        if i not in range(4):
            raise ValueError('Only A and B')
        if any(not (cache/f'run{i}-{name}').is_file() for name in ref.FILES):
            raise FileNotFoundError('Existing Tyrex A/B cache required')


def session(i):
    check_cache([i])
    # The gyroscope defines the initial axis. Neither optical position nor heading is read here.
    _, f, g, shift = base.files(i)
    acc, gyro = np.loadtxt(f), np.loadtxt(g)
    offset = float(np.loadtxt(shift))
    imu = ref.align(acc, gyro, offset)
    acc[:, 0] += offset
    gyro[:, 0] += offset
    return imu, acc, gyro


def sensors(imu, acc, gyro, start, end):
    x = ref.model.inputs(imu, np.arange(1, end+1, dtype=float))
    ang, extra = base.relative(base.project(acc, gyro, end), start-1)
    extra = extra.astype('f4').astype(float)
    return dict(x=x, angle=ang, local=extra[:, :10]+1j*extra[:, 10:20])


def train_rows():
    check_cache((0, 1))
    rows = []
    for i in (0, 1):
        r = base.load(i)
        if r['start'] != START[i]:
            raise ValueError('Training protocol changed')
        extra = r['features'][:, -23:]
        r['local'] = extra[:, :10].astype(float)+1j*extra[:, 10:20]
        r['parts'] = m.blocks(r['start'], r['end'])
        r['valid1'] = np.array([ref.reference(r, j, 1) is not None for j in range(r['end'])])
        rows.append(r)
    return rows


def speed_fit(rows, held):
    """Replicate the previous speed estimator. Training labels only enter here."""
    if not held:
        # Reuse the published scalar-label arithmetic exactly. A vectorized division
        # shifted a tree split despite equal training predictions to machine precision.
        net = base.train(rows)
        return net['distance'], net['average'], net['count']
    design, target = [], []
    for r in rows:
        i = np.flatnonzero(r['valid1'] & m.training_mask(r['parts'], held, r['end']))
        q = base.xy(r)
        y = q[(i+1)*base.HZ]-q[i*base.HZ]
        design.append(r['x'][i])
        # Reproduce training arithmetic including the former rotation convention.
        # The norm removes the training yaw. At inference only IMU features are used.
        target.append(abs(y/(r['heading']*r['angle'][i])))
    distances = np.concatenate(target)
    forest = ExtraTreesRegressor(n_estimators=128, min_samples_leaf=5,
                                 random_state=base.SEED, n_jobs=1)
    forest.fit(np.vstack(design), distances)
    return forest, float(distances.mean()), len(distances)


def extract(data, speed, avg, first, h):
    idx = first[:, None]+np.arange(h)
    return m.features(speed[idx], data['angle'][idx], data['local'][idx], avg)


def fold_rows(rows, net, held):
    x, residual, group = [], [], []
    forest, avg, _ = net
    for i, r in enumerate(rows):
        speed = forest.predict(r['x'])
        times = r['parts'][held]
        for j, h in enumerate(m.LENGTHS):
            first = np.array([k for k in times[:len(times)-h+1]
                              if ref.reference(r, k, h) is not None], int)
            data, old = extract(r, speed, avg, first, h)
            y = np.array([ref.reference(r, k, h)[0] for k in first])
            x.append(data)
            residual.append(y-old['speed'])
            group.append(np.full(len(y), 2*i+j))
    return np.vstack(x), np.concatenate(residual), np.concatenate(group)


def train():
    rows = train_rows()
    # Nested blocking: even the base model used to produce another fold's residual
    # never trains on the outer fold used to select the correction width and penalty.
    held_out = {}
    for i in m.FOLDS:
        held_out[i] = fold_rows(rows, speed_fit(rows, (i,)), i)
    pair = {}
    for i in m.FOLDS:
        for j in m.FOLDS:
            if j >= i:
                continue
            net = speed_fit(rows, (i, j))
            pair[i, j] = fold_rows(rows, net, j)
            pair[j, i] = fold_rows(rows, net, i)
    def join(parts):
        return tuple(np.concatenate(z, axis=0) for z in zip(*parts, strict=True))
    def objective(width, penalty):
        loss = []
        for i in m.FOLDS:
            fit = join([pair[i, j] for j in m.FOLDS if i != j])
            model = m.fit(*fit, width, penalty)
            x, y, group = held_out[i]
            loss.append(m.weights(group) @ abs(m.apply(x, model)-x[:, 0]-y))
        return float(np.mean(loss))
    _, width, penalty = min((objective(k, p), k, p) for k in m.WIDTHS for p in m.PENALTIES)
    fit = join(list(held_out.values()))
    model = m.fit(*fit, width, penalty)
    full = speed_fit(rows, ())
    return full, model, np.bincount(fit[2]).tolist()


def locked(full, model):
    forest, avg, n = full
    h = hashlib.sha256(json.dumps([model, avg, n], sort_keys=True).encode())
    for tree in forest.estimators_:
        for key in ('children_left', 'children_right', 'feature', 'threshold', 'value'):
            h.update(np.ascontiguousarray(getattr(tree.tree_, key)).tobytes())
    return h.hexdigest()


def predict(inputs, start, end, full, model):
    state = sensors(*inputs, start, end)
    forest, avg, _ = full
    speed = forest.predict(state['x'])
    result = {}
    for h in m.LENGTHS:
        first = np.arange(start, end-h+1, h)
        x, old = extract(state, speed, avg, first, h)
        result[h] = dict(first=first, corrected=m.apply(x, model), **old)
    return result


def grade(row, result, h, prev):
    first = result['first']
    keep = np.array([ref.reference(row, i, h) is not None for i in first])
    if not keep.any() or keep.sum() != prev['n'] or (~keep).sum() != prev['excluded']:
        raise ValueError('Evaluation intervals changed')
    t = first[keep]
    labels = np.array([ref.reference(row, i, h) for i in t])
    y, path = labels.T
    joint = np.array([all(ref.reference(row, i, h, j) is not None for j in (-3, 3)) for i in t])
    shifts = np.array([[ref.reference(row, i, h, j)[0] for i in t[joint]] for j in (-3, 0, 3)])
    if not joint.any() or int(joint.sum()) != prev['shift_n']:
        raise ValueError('Sensitivity intervals changed')
    scores = {}
    for name, value in result.items():
        if name == 'first':
            continue
        pred = value[keep]
        err = pred-y
        scores[name] = ref.stats(err) | dict(
            shift_mae_m=abs(pred[joint]-shifts).mean(1).round(5).tolist())
        if name in ('rotate', 'speed'):
            if base.measure(abs(err)) != prev['scores'][name]['length_m']:
                raise ValueError('Frozen comparison mismatch')
    diff = abs(result['corrected'][keep]-y)-abs(result['speed'][keep]-y)
    return dict(n=len(t), excluded=int((~keep).sum()), shift_n=int(joint.sum()),
                chord_m=ref.rounded(y.mean()), sum_1s_m=ref.rounded(path.mean()),
                better=int((diff < -1.e-8).sum()), worse=int((diff > 1.e-8).sum()),
                tie=int((abs(diff) <= 1.e-8).sum()), scores=scores)


def development(i, full, model, previous):
    if i not in (2, 3):
        raise ValueError('Development B only')
    inputs = session(i)
    # Sessions last 120 s. Cap to the latest complete second covered by the IMU.
    end = min(119, int(np.floor(inputs[0][-1, 0])))
    start = START[i]
    result = predict(inputs, start, end, full, model)
    half = end//2
    prefix = predict(tuple(a[a[:, 0] <= half] for a in inputs), start, half, full, model)
    for h, values in prefix.items():
        for k, v in values.items():
            np.testing.assert_allclose(result[h][k][:len(v)], v, rtol=0., atol=1.e-9)
    # No optical reference or global heading was supplied to predict.
    qa, row = ref.session(i)
    if row is None or not qa['sync']['usable'] or end != row['end'] or start != previous['anchor_second']:
        raise ValueError('Unexpected timing or alignment')
    return {str(h): grade(row, result[h], h, previous['intervals'][str(h)]) for h in m.LENGTHS}


def main():
    source = version()
    full, model, counts = train()
    seal = locked(full, model)
    print('Training committed', seal, model['width'], model['penalty'], counts, flush=True)
    check_cache((2, 3))
    if len({ref.digest(base.files(i)[0]) for i in range(4)}) != 4:
        raise ValueError('Repeated reference')
    previous = json.loads((ROOT/'carry_vector/metrics.json').read_text('utf8'))
    if previous['training_count'] != full[2]:
        raise ValueError('Different speed model training split')
    dev = {k: development(i, full, model, previous['development'][k])
           for i, k in enumerate(ref.MODES, 2)}
    mean = {name: ref.rounded(np.mean([d['scores'][name]['mae_m']
                                       for r in dev.values() for d in r.values()]))
            for name in ('speed', 'rotate', 'distance_sum', 'corrected')}
    report = dict(source=source, model_sha256=seal, training=dict(
        seconds=full[2], windows=counts, width=model['width'], penalty=model['penalty']),
        development=dev, macro_mae_m=mean)
    if source != version() or seal != locked(full, model):
        raise ValueError('Inputs or model changed')
    if OUTPUT.exists():
        if json.loads(OUTPUT.read_text('utf8')) != report:
            raise ValueError('Results changed')
    else:
        with OUTPUT.open('x', encoding='utf8', newline='\n') as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write('\n')
    print(mean, flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
