"""Frozen, development-only replay. Serial. Intermediate coordinates stay in pipes."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
import csv
import json
import subprocess
import numpy as np

from graph_walker import beam, data, display, freeze, match, motion, pace, transfer
from graph_walker.fetch import ROOT, verify
from pace_transfer import model as mixed
from pace_transfer.export import NAME
from stride_bridge.packing import encode
from lift_inertial.review import read, stamp
from lift_inertial.run import save
from progress_lag import replay as old
from bearing_axis.walks import paired
from bearing_axis.diagnose import offsets, classify

HERE = Path(__file__).resolve().parent
FILES = """PLAN.md particles.mjs session.mjs topology.mjs replay.mjs evaluate.py
../ARCHITECTURE.md ../stride_bridge/live.mjs ../stride_bridge/packing.py ../imu_bridge/input.mjs
../progress_lag/replay.py ../progress_lag/metrics.json ../progress_lag/freeze.json
../bearing_axis/walks.py ../bearing_axis/diagnose.py ../graph_walker/display.py
../graph_walker/dev.py ../graph_walker/beam.py ../graph_walker/pace.py ../graph_walker/match.py
../graph_walker/data.py ../graph_walker/transfer.py ../graph_walker/motion.py
../pace_transfer/model.py ../pace_transfer/portable.json ../pace_sources/wu.py""".split()
ARMS = ('primary', 'seed27', 'seed28', 'noResample')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def train():
    model = mixed.fit((mixed.stack(mixed.graph_rows()), mixed.stack(mixed.optical_rows())))
    fingerprint = freeze.digest(model)
    prior = read(HERE / '../progress_lag/freeze.json')['train']['prior']['joint']
    require(fingerprint == prior, 'Unexpected training output')
    raw = encode(model)
    digest = sha256(raw).hexdigest()
    require(digest == read(HERE / '../pace_transfer/portable.json')['digest'], 'Model bytes')
    require((ROOT / NAME).read_bytes() == raw, 'Run python -m pace_transfer.export first')
    save(HERE / 'freeze.json', dict(training=fingerprint, model=digest,
         inputs={f: stamp(HERE / f) for f in FILES}))
    return model, digest


def validation():
    for f in ('Floor Plans.zip', 'batch_FF_2.csv', 'Ground Truths.zip', 'IMU.zip'):
        verify(ROOT / f)
    with ZipFile(ROOT / 'Floor Plans.zip') as z:
        net = beam.Network(json.loads(z.read('Floor Plans/FF_p2.json')), data.SCALE[2])
    with (ROOT / 'batch_FF_2.csv').open(encoding='utf-8-sig') as f:
        rows = [r for r in csv.DictReader(f) if int(r['Include'])]
    require(len(rows) == len({r['Trajectory Name'] for r in rows}) == 64, 'Coverage')
    paths = display.Paths(net)
    edges = np.column_stack([paths.start, paths.end, net.start, net.end]).tolist()
    return paths, edges, transfer.read_walks(2, rows)


def stream(obs, t, edges, digest):
    ticks = [dict(seconds=s) for s in t]
    for k, tag in [('accel', 'TotalAcceleration'), ('gyro', 'Gyroscope'), ('gravity', 'Gravity')]:
        a = obs.sensors[tag]
        cuts = np.searchsorted(a[:, 0], t, side='right')
        for frame, i, j in zip(ticks, [0, *cuts[:-1]], cuts, strict=True):
            frame[k] = a[i:j].tolist()
    inputs = dict(edges=edges, origin=obs.origin.tolist(), heading=obs.heading, ticks=ticks)
    command = ['node', '--v8-pool-size=1', str(HERE / 'replay.mjs'), str(ROOT / NAME), digest]
    p = subprocess.run(command, input=json.dumps(inputs, allow_nan=False).encode(),
                       stdout=subprocess.PIPE, check=True, timeout=120)
    return json.loads(p.stdout)


def assess(t, r, truth):
    pred = (t, np.asarray(r['trace'], dtype=float))
    row = match.evaluate(pred, truth)
    row.pop('jump')
    row.update(motion.extra(pred, truth))
    row.update({k: r[k] for k in ('sumESS', 'missingFrames', 'refreshes', 'fast')})
    errors = offsets(pred, truth)
    dist = np.linalg.norm(errors, axis=1)
    causes = Counter(classify(truth, i, errors[i]) for i in np.flatnonzero(truth.use)
                     if not (dist[i] <= 5))
    require(sum(causes.values()) == row['marks'] - row['hit5'], 'Missing cause')
    return row, dist[truth.use], causes


def summarize(rows, reference):
    total, causes = Counter(), Counter()
    for r, _, c in rows:
        total.update(r)
        causes.update(c)
    total['meanESS'] = round(total.pop('sumESS') / max(1, total['frames'] - total['missingFrames']), 4)
    x = [r[1] for r in reference]
    y = [r[1] for r in rows]
    delta = paired([(i, None) for i in x], [(i, None) for i in y])
    for m in (3, 5):
        a, b = np.concatenate(x) <= m, np.concatenate(y) <= m
        require(len(a) == len(b) == total['marks'] and int(sum(b)) == total['hit' + str(m)], 'Metric')
        delta[str(m)] = dict(gained=int(sum(~a & b)), lost=int(sum(a & ~b)))
    return dict(display=dict(total), paired=delta, errors=dict(causes))


def passes(a, b):
    return bool(a['hit5'] > b['hit5'] and a['hit3'] >= b['hit3'] and a['ends'] >= b['ends']
                and a['afterHit'] >= b['afterHit'] and a['episodes'] <= b['episodes']
                and a['episodes'] == a['recovered'] and not any(a[k] for k in
                ('fast', 'missing', 'missingFrames', 'endMissing')))


def run():
    model, digest = train()
    print('Verified training and locked inputs', flush=True)
    paths, edges, walks = validation()
    reference, shadow = [], []
    results = {arm: [] for arm in ARMS}
    max_speed = max_heading = 0.
    for i, (obs, truth) in enumerate(walks, 1):
        values = pace.prepare(obs)
        t, x, h, ok, origin = values
        v = pace.speed(values, model)
        output = stream(obs, t, edges, digest)
        speed, heading = np.asarray(output['motion'], dtype=float).T
        require(np.array_equal(np.isfinite(heading), ok), 'Inconsistent validity')
        max_speed = max(max_speed, float(np.max(np.abs(speed - v))))
        max_heading = max(max_heading, float(np.max(np.abs(heading[ok] - h[ok]))))
        original = old.measure(paths, values, v, truth)
        reference.append(original)
        same = np.array_equal(speed, v) and np.array_equal(heading, h, equal_nan=True)
        shadow.append(original if same else old.measure(paths, (t, x, heading, ok, origin), speed, truth))
        for arm in ARMS:
            results[arm].append(assess(t, output['arms'][arm], truth))
        if i % 16 == 0:
            print('Replayed', i, flush=True)
    baseline = old.summarize(reference)
    require(baseline == read(HERE / '../progress_lag/metrics.json')['graph']['joint'], 'Control')
    other = old.summarize(shadow)
    arms = {k: summarize(rows, shadow) for k, rows in results.items()}
    candidate = arms['primary']['display']
    report = dict(freeze=stamp(HERE / 'freeze.json'), reusedDevelopment=True, stationTracks=0,
                  fieldVerified=False, testOpened=False, adopted=False, reference=baseline,
                  sameInputReference=other, sensorParity=dict(maxSpeedMps=round(max_speed, 12),
                  maxHeadingRad=round(max_heading, 12)), arms=arms,
                  graphPass=passes(candidate, baseline['display']) and passes(candidate, other['display']))
    save(HERE / 'metrics.json', report)
    print(report['sensorParity'], 'passes', report['graphPass'])
    for k, arm in arms.items():
        print(k, arm['display']['hit3'], arm['display']['hit5'], arm['display']['ends'])


if __name__ == '__main__':
    run()
