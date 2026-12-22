"""Compare phone-axis and magnetic headings with the same distance estimator."""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS',
            'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from threadpoolctl import threadpool_limits
from axis_walk import bearing
from carry import motion
from carry_vector import experiment as cv
from carry_evidence import running as ref
from carry_field.study import OxfordCache
from uah_trial.verify import digest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = Path(os.environ.get('JIHAGIL_DATA', ROOT.parent/'station-guide/research/tracking-95-cache'))
# Only five already-used synchronized training pairs in each condition.
ALLOWED = {
    'running': 'abe74c50b99744e529898fac708488057aba3c726860475550cbd2e96c02063f',
    'handheld': 'ab18201232045aa06c6fcebd95700df1721f4178d79d3ecf83282cbd03cd6ef0',
    'pocket': 'eb57b250850ce7c4f77d96e70826837f7d500f74e997c777b80ba51e3c197e91',
}


def stamp():
    return {file: digest(ROOT/file) for file in (
        'axis_carry/PLAN.md', 'axis_carry/study.py', 'axis_walk/bearing.py',
        'axis_walk/bearing.json', 'carry_vector/experiment.py', 'carry_vector/metrics.json',
        'carry_evidence/running.py', 'carry_evidence/manifest.json', 'carry_field/study.py',
        'field_turn/inertial.py', 'carry_distance/model.py', 'carry/motion.py',
        'carry_motion/full.json', 'run_motion/source.py', 'tracking/motion.py')}


def local_only(i, key):
    if i not in (0, 1, 2, 3) or key not in ref.FILES:
        raise ValueError('Only Tyrex A/B development streams')
    parent = DATA/'carry-evidence01'
    path = parent/f'run{i}-{key}'
    manifest = json.loads((ref.HERE/'manifest.json').read_text('utf8'))
    if (path.resolve().parent != parent.resolve() or path.resolve().is_relative_to(ROOT)
            or [path.stat().st_size, ref.digest(path)] != manifest[path.name]):
        raise ValueError('Unexpected Tyrex input')
    return path


def permitted(cache, mode):
    if mode not in ALLOWED:
        raise ValueError('Not a registered OxIOD condition')
    pairs = cache.pairs(mode)
    if len(pairs) != 5 or sha256(str(pairs).encode()).hexdigest() != ALLOWED[mode]:
        raise ValueError('Changed OxIOD training selection')
    return pairs


def unit(x):
    return x/np.maximum(abs(x), 1.e-10)


def recent(z, n=24):
    total = np.cumsum(z)
    total[n:] -= total[:-n].copy()
    return total/np.minimum(n, np.arange(1, len(total)+1))


def magnetic(t, acc, gyro, field, end, angle):
    # Adapt only these three synchronized IMU streams. The source has no
    # separate high-resolution receipt time, so both clocks are nominal.
    if (t.ndim != 1 or len(t) < 100*end+1 or not np.allclose(np.diff(t), .01)
            or any(x.shape != (len(t), 3) or not np.isfinite(x).all()
                   for x in (acc, gyro, field))):
        raise ValueError('Expected complete synchronized 100 Hz sensor frames')
    buf = BytesIO()
    for tag, x in [('ACCE', acc), ('GYRO', gyro), ('MAGN', field)]:
        np.savetxt(buf, np.c_[t, t, x], fmt=tag+';%.2f;%.2f;%.15g;%.15g;%.15g;3')
    hd, quality = bearing.extract(buf.getvalue(), .5*np.arange(1, 2*end+1))
    return (hd*quality*np.exp(1j*angle)).reshape(end, 2).mean(1)


def rotation(axes, start, corrected=None, field=None):
    """No trajectory labels. Output rotation relative to the single launch second."""
    if (axes.ndim != 3 or axes.shape[1:] != (100, 3) or not np.isfinite(axes).all()
            or not 1 <= start <= len(axes)):
        raise ValueError('Invalid rotation stream or launch')
    idx = start-1
    gyro = cv.relative(axes, idx)[0]
    out, losses = {'gyro': gyro}, {}
    def add(name, estimate):
        if estimate.shape != gyro.shape or not np.isfinite(estimate).all():
            raise ValueError('Unavailable heading')
        usable = (abs(estimate) >= .2) & (abs(estimate[idx]) >= .2)
        u = unit(estimate)
        out[name] = np.where(usable, u*u[idx].conjugate(), gyro)
        losses[name] = int((~usable[start:]).sum())
    mean = axes.mean(1)
    add('screen', mean[:, 1])
    add('best_axis', mean[:, abs(mean[idx]).argmax()])
    if corrected is None and field is None:
        return out, losses
    if (corrected is None or field is None or field.shape != axes.shape
            or corrected.shape != gyro.shape):
        raise ValueError('Expected both magnetic channels')
    # Single-axis heading. A fixed angle cancels in the relative comparison.
    add('bearing', corrected)
    add('bearing_gyro', gyro*recent(corrected*gyro.conj()))
    # All three device axes project the field back to the integrated gyro
    # frame. Turning the phone rotates both the axes and the vector. Their
    # product should be stationary except for drift and magnetic changes.
    north = np.sum(axes*field, axis=2).mean(1)
    signal = north/np.maximum(abs(north), 15.)
    add('field_gyro', gyro*recent(signal.conj()))
    return out, losses


def ox_predict(raw, start, angle, weights):
    end = (len(raw)-1)//100
    a = raw[:100*end+1]
    t = np.arange(len(a))/100.
    acc = -9.80665*(a[:, 7:10]+a[:, 10:13])
    gyro, field = a[:, 4:7], a[:, 13:16]
    x, valid = motion.bins(t, np.c_[acc, gyro], np.arange(1., end+1))
    if not valid.all():
        raise ValueError('Missing acceleration or gyro')
    speed = motion.predict(motion.signals(x), weights)
    axes = cv.project(np.c_[t, acc], np.c_[t, gyro], end)
    hd = magnetic(t, acc, gyro, field, end, angle)
    courses, losses = rotation(axes, start, hd, field[1:].reshape(end, 100, 3))
    return {k:speed*u for k, u in courses.items()}, losses


def launch(q, rate, valid):
    # Stop at the first valid moving second. No later fix or direction
    # enters the predictor. Discard this segment from every metric.
    for i in range(1, (len(q)-1)//rate):
        a, b = i*rate, (i+1)*rate
        if valid[a:b+1].all() and abs(q[b]-q[a]) >= .5:
            return i+1, unit(q[b]-q[a])
    raise ValueError('No starting segment')


def scores(mode, q, valid, rate, start, direction, predictions, losses):
    end = len(predictions['gyro'])
    if (any(len(v) != end or not np.isfinite(v).all() for v in predictions.values())
            or len(q) <= rate*end or len(valid) != len(q) or start >= end
            or abs(abs(direction)-1.) > 1.e-6):
        raise ValueError('Bad reference or prediction')
    record = dict(mode=mode, start=start, seconds=end-start, fallback=losses, spans={})
    for h in (1, 3, 5):
        first = np.arange(start, end-h+1, h)
        ix = np.array([i for i in first if valid[i*rate:(i+h)*rate+1].all()], int)
        y = q[(ix+h)*rate]-q[ix*rate]
        use = abs(y) >= .5
        row = dict(n=len(ix), excluded=len(first)-len(ix), angle_n=int(use.sum()),
                   leftover=(end-start)%h, errors={})
        for name, moves in predictions.items():
            offsets = np.array([moves[j:j+h].sum() for j in ix])*direction
            row['errors'][name] = dict(vector_m=abs(offsets-y),
                                      angle_deg=cv.direction(offsets[use], y[use]))
        record['spans'][str(h)] = row
    # Signed direction changes cancel the launch heading. Same nonoverlapping
    # pairs and 0.5m minimum displacement rule as carry_vector.
    pairs = np.arange(start, end-1, 2)
    pairs = np.array([j for j in pairs if valid[j*rate:(j+2)*rate+1].all()
                      and np.min(abs(np.diff(q[j*rate:(j+2)*rate+1:rate]))) >= .5], int)
    y0 = q[(pairs+1)*rate]-q[pairs*rate]
    y1 = q[(pairs+2)*rate]-q[(pairs+1)*rate]
    record['turn'] = {k:cv.direction(u[pairs+1]*u[pairs].conj(), y1*y0.conj())
                      for k, u in predictions.items()}
    return record


def prefix(views, early):
    if views.keys() != early.keys():
        raise ValueError('Different methods on truncated input')
    for k, u in early.items():
        np.testing.assert_allclose(views[k][:len(u)], u, atol=1.e-5, rtol=0.)


def oxford():
    reader = OxfordCache()
    report = json.loads(bearing.REPORT.read_text('utf8'))
    if report['source'] != bearing.source():
        raise ValueError('Changed bearing code')
    angle = report['folds']['None']['radians']
    weights = json.loads((ROOT/'carry_motion/full.json').read_text('utf8'))
    rows, seen = [], set()
    for mode in ALLOWED:
        for imu, vi in permitted(reader, mode):
            raw = np.loadtxt(BytesIO(reader.read(imu)), delimiter=',')
            xy = np.loadtxt(BytesIO(reader.read(vi)), delimiter=',', usecols=(2, 3))
            if (raw.shape != (len(xy), 16) or not np.isfinite(xy).all()
                    or not np.isfinite(raw).all()):
                raise ValueError('Invalid synchronized frames')
            fingerprint = sha256(raw[:, 4:].astype('<f4').tobytes()).digest()
            if fingerprint in seen:
                raise ValueError('Duplicate sensor stream')
            seen.add(fingerprint)
            q = xy[:, 0]+1j*xy[:, 1]
            valid = np.ones(len(q), bool)
            start, direction = launch(q, 100, valid)
            views, losses = ox_predict(raw, start, angle, weights)
            half = (len(raw)-1)//200
            early, _ = ox_predict(raw[:100*half+1], start, angle, weights)
            prefix(views, early)
            rows.append(scores(mode, q, valid, 100, start, direction, views, losses))
        print('Completed', mode, len(rows), flush=True)
    return rows


def tyrex_predict(start, speed, acc, gyro, end):
    axes = cv.project(acc, gyro, end)
    rotations, losses = rotation(axes, start)
    return {k:speed[:end]*u for k, u in rotations.items()}, losses


def tyrex():
    # The original fetch helper can download missing files. It is replaced
    # here even in the nested loader and has no network fallback.
    files = [local_only(i, 'ref.mat') for i in range(4)]
    if len({ref.digest(f) for f in files}) != 4:
        raise ValueError('Duplicate reference')
    with patch.object(ref, 'fetch', local_only):
        net = cv.train([cv.load(i) for i in (0, 1)])
        if net['count'] != 222:
            raise ValueError('Training population changed')
        rows = []
        for i, mode in [(2, 'pocket'), (3, 'hand')]:
            row = cv.load(i)
            acc, gyro, shift = [np.loadtxt(local_only(i, k)) for k in ref.FILES[1:]]
            acc[:, 0] += float(shift)
            gyro[:, 0] += float(shift)
            speed = net['distance'].predict(row['x'])
            views, losses = tyrex_predict(row['start'], speed, acc, gyro, row['end'])
            half = row['end']//2
            early, _ = tyrex_predict(row['start'], net['distance'].predict(row['x'][:half]),
                                      acc[acc[:, 0] <= half], gyro[gyro[:, 0] <= half], half)
            prefix(views, early)
            rows.append(scores(mode, cv.xy(row), row['valid'], cv.HZ, row['start'],
                               row['heading'], views, losses))
        return rows


def metric(values):
    return dict(mae=ref.rounded(values.mean()), p90=ref.rounded(np.percentile(values, 90)))


def summarize(rows):
    methods = list(rows[0]['turn'])
    result = dict(logs=len(rows), prefix_checks=len(rows),
                  start_s=[min(r['start'] for r in rows), max(r['start'] for r in rows)],
                  seconds=sum(int(r['seconds']) for r in rows),
                  fallback={m:sum(r['fallback'][m] for r in rows) for m in rows[0]['fallback']},
                  intervals={})
    for h in ('1', '3', '5'):
        group = [r['spans'][h] for r in rows]
        obj = {k:sum(int(g[k]) for g in group) for k in ('n', 'excluded', 'angle_n', 'leftover')}
        obj['scores'] = {}
        for m in methods:
            s = {k:metric(np.concatenate([g['errors'][m][k] for g in group]))
                 for k in ('vector_m', 'angle_deg')}
            s['vector_gain_logs'] = sum(int(g['errors'][m]['vector_m'].mean()
                                             < g['errors']['gyro']['vector_m'].mean()) for g in group)
            obj['scores'][m] = s
        result['intervals'][h] = obj
    result['turn_pairs'] = sum(len(r['turn']['gyro']) for r in rows)
    result['turn_deg'] = {m:metric(np.concatenate([r['turn'][m] for r in rows]))
                          for m in methods}
    return result


def validate(ty):
    baseline = json.loads((cv.HERE/'metrics.json').read_text('utf8'))['development']
    for mode, aggregate in ty.items():
        control = baseline[mode]
        for h, row in aggregate['intervals'].items():
            before = control['intervals'][h]
            for k in ('n', 'excluded', 'angle_n'):
                if row[k] != before[k]:
                    raise ValueError('Changed intervals')
            for metric_name in ('angle_deg', 'vector_m'):
                if row['scores']['gyro'][metric_name] != before['scores']['speed'][metric_name]:
                    raise ValueError('Changed gyro control')
        if aggregate['turn_deg']['gyro'] != control['course']['angle_change_deg']['speed']:
            raise ValueError('Changed turn metric')


def main():
    before = stamp()
    parts = tyrex()
    ty = {r['mode']:summarize([r]) for r in parts}
    validate(ty)
    print('Tyrex matched', flush=True)
    rows = oxford()
    ox = {k:summarize([r for r in rows if r['mode'] == k]) for k in ALLOWED}
    if before != stamp():
        raise ValueError('Source drift')
    result = dict(source=before, tyrex=ty, oxiod=ox)
    out = HERE/'results.json'
    if out.exists():
        if json.loads(out.read_text('utf8')) != result:
            raise ValueError('Unexpected aggregate drift')
    else:
        out.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', 'utf8', newline='\n')


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
