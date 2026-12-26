"""Observe the frozen primary arm before and after selection. This is not a tracker."""
from collections import Counter
import json
import subprocess
import numpy as np
from .evaluate import HERE, ROOT, NAME, pace, validation, require, read, save, stamp, assess
from graph_walker.dev import previous


def observe(obs, t, edges, digest):
    ticks = [dict(seconds=s) for s in t]
    for k, tag in [('accel', 'TotalAcceleration'), ('gyro', 'Gyroscope'), ('gravity', 'Gravity')]:
        sensor = obs.sensors[tag]
        cuts = np.searchsorted(sensor[:, 0], t, side='right')
        for frame, i, j in zip(ticks, [0, *cuts[:-1]], cuts, strict=True):
            frame[k] = sensor[i:j].tolist()
    data = dict(edges=edges, origin=obs.origin.tolist(), heading=obs.heading, ticks=ticks)
    command = ['node', '--v8-pool-size=1', str(HERE / 'observe.mjs'), str(ROOT / NAME), digest]
    res = subprocess.run(command, input=json.dumps(data, allow_nan=False).encode(),
                         stdout=subprocess.PIPE, check=True, timeout=120)
    return json.loads(res.stdout)


def record(t, frames, truth, cases, checks):
    require(len(t) == len(frames), 'Clock mismatch')
    visible = [frame[2] if frame else [None, None] for frame in frames]
    scores = assess(t, dict(trace=visible, missingFrames=0, sumESS=0, refreshes=0, fast=0), truth)[0]
    checks.update(scores)
    ix = previous(t, truth.time)
    for i in np.flatnonzero(truth.use):
        j = ix[i]
        frame = frames[j] if j >= 0 and truth.time[i] - t[j] <= .250000001 else None
        if frame is None:
            for counts in cases.values():
                counts['missing'] += 1
            continue
        before, goal, displayed, after = frame
        dist = lambda p: np.linalg.norm(np.array(p) - truth.points[i], axis=-1)
        pre, post = min(dist(before)), min(dist(after))
        want, actual = dist(goal), dist(displayed)
        for radius, counts in cases.items():
            counts['bankBefore'] += int(pre <= radius)
            counts['bankAfter'] += int(post <= radius)
            counts['vanished'] += int(pre <= radius < post)
            counts['displayHit'] += int(actual <= radius)
            counts['targetHit'] += int(want <= radius)
            counts['rescued'] += int(actual <= radius < want)
            if actual > radius:
                cause = ('display' if want <= radius else 'choice' if pre <= radius else 'uncovered')
                counts[cause] += 1


def run():
    lock = read(HERE / 'freeze.json')
    for path, digest in lock['inputs'].items():
        require(stamp(HERE / path) == digest, 'Frozen file changed')
    expected = read(HERE / 'metrics.json')['arms']['primary']['display']
    cases = {radius: Counter({k: 0 for k in ('missing', 'display', 'choice', 'uncovered')})
             for radius in (3, 5)}
    checks = Counter()
    _, edges, walks = validation()
    for i, (obs, truth) in enumerate(walks, 1):
        t = pace.prepare(obs)[0]
        frames = observe(obs, t, edges, lock['model'])
        record(t, frames, truth, cases, checks)
        if i % 16 == 0:
            print('Diagnosed', i, flush=True)
    for k in ('frames', 'marks', 'trips', 'missing', 'hit3', 'hit5', 'episodes', 'recovered',
              'afterHit', 'ends', 'endErrorCm'):
        require(checks[k] == expected[k], 'Wrong shadow ' + k)
    for radius, counts in cases.items():
        require(counts['displayHit'] == checks['hit' + str(radius)] and
                sum(counts[k] for k in ('displayHit', 'missing', 'display', 'choice', 'uncovered'))
                == checks['marks'], 'Partition')
    sources = {p: stamp(HERE / p) for p in ('metrics.json', 'observe.mjs', 'observe.py')}
    report = dict(postHoc=True, fieldVerified=False, inputs=sources,
                  stages={str(k): dict(v) for k, v in cases.items()})
    print(report['stages'])
    save(HERE / 'stages.json', report)


if __name__ == '__main__':
    run()
