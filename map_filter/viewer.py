"""Paired follow-up on the reused single-floor development graph only."""
import json
import subprocess
import numpy as np
from .evaluate import HERE, ROOT, NAME, pace, validation, require, read, save, stamp, assess, summarize, passes


def observe(obs, t, edges, digest):
    ticks = [dict(seconds=s) for s in t]
    for k, tag in [('accel', 'TotalAcceleration'), ('gyro', 'Gyroscope'), ('gravity', 'Gravity')]:
        sensor = obs.sensors[tag]
        cuts = np.searchsorted(sensor[:, 0], t, side='right')
        for frame, i, j in zip(ticks, [0, *cuts[:-1]], cuts, strict=True):
            frame[k] = sensor[i:j].tolist()
    data = dict(edges=edges, origin=obs.origin.tolist(), heading=obs.heading, ticks=ticks)
    command = ['node', '--v8-pool-size=1', str(HERE / 'viewer.mjs'), str(ROOT / NAME), digest]
    res = subprocess.run(command, input=json.dumps(data, allow_nan=False).encode(),
                         stdout=subprocess.PIPE, check=True, timeout=120)
    return json.loads(res.stdout)


def run():
    lock = read(HERE / 'freeze.json')
    q = read(HERE / 'metrics.json')
    for p, digest in lock['inputs'].items():
        require(stamp(HERE / p) == digest, 'Source drift')
    sources = {p: stamp(HERE / p) for p in ('DISPLAY.md', 'utility.mjs', 'viewer.mjs', 'viewer.py',
                                            'freeze.json', 'metrics.json', 'stages.json')}
    save(HERE / 'display-lock.json', sources)
    arms = {'control': [], 'candidate': []}
    _, edges, walks = validation()
    for i, (obs, truth) in enumerate(walks, 1):
        t = pace.prepare(obs)[0]
        traces = observe(obs, t, edges, lock['model'])
        for key, rows in arms.items():
            r = dict(trace=traces[key], missingFrames=sum(x is None for x, _ in traces[key]),
                     sumESS=0, refreshes=0, fast=0)
            rows.append(assess(t, r, truth))
        if i % 16 == 0:
            print('Display replay', i, flush=True)
    results = {k: summarize(v, arms['control']) for k, v in arms.items()}
    for m in results.values():
        del m['display']['meanESS'], m['display']['refreshes']
    previous = q['arms']['primary']['display']
    for k, v in results['control']['display'].items():
        require(previous[k] == v, 'Shadow drift ' + k)
    scores = results['candidate']['display']
    keep = passes(scores, previous) and passes(scores, q['reference']['display'])
    report = dict(freeze=stamp(HERE / 'display-lock.json'), postHoc=True, reusedDevelopment=True,
                  fieldVerified=False, graphPass=keep, **results)
    print(report['candidate'], 'passes', keep)
    save(HERE / 'display.json', report)


if __name__ == '__main__':
    run()
