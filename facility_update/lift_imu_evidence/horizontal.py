"""Diagnostic only: keep the original OS clock and horizontal model, compare deltas."""
from base64 import b64encode
from collections import defaultdict
from hashlib import sha256
import json
from subprocess import run

import numpy as np

from perfloc_source import reference, inspect_development as dev
from perfloc_track import raw, marks
from pressure_onset.lift_motion import play
from .detector import Detector
from .run import HERE, digest, script, store
from .detector import summarize


def infer(rows, bins):
    sensor = Detector()
    index = 0
    held = 0j
    output = []
    for row in rows:
        tick, _, east, north = row[:4]
        if tick != (len(output)+1)*.5:
            raise ValueError('Different clock')
        delta = complex(east, north)
        close = opened = False
        while index < min(len(bins), int(tick*4)):
            result = sensor.step(bins[index])
            opened |= bool(result.departure)
            close |= bool(result.braking)
            index += 1
        if opened:
            held = 0j
        active = sensor.riding is not None or close
        if not active:
            held = 0j
        else:
            held += delta
        output.append([delta, 0j if active else delta, delta-held if close else delta])
        if close:
            held = 0j
    return np.asarray(output)


def predict():
    assert json.loads((HERE/'lock.json').read_text('utf8'))['files'] == script()
    old = json.loads((play.HERE/'lock.json').read_text('utf8'))
    assert old['source'] == play.version()
    outputs = {}
    verify = sha256()
    fixed = sha256()
    base = sha256()
    with reference.archive() as z:
        streams = dev.index(z)
        for task in ('AS5', 'AS4'):
            for unit in raw.DEVICES:
                launch = marks.start(task, unit)[0]
                buf, counter = play.callbacks(z.read(streams[task, raw.MODELS[unit]]),
                                              round(launch*1000))
                source = b'start\n'+b64encode(buf)+b'\nend\n'
                res = run(['node', str(play.HERE/'replay.mjs'), str(play.PACE)],
                          input=source, stdout=-1, check=True).stdout.strip()
                assert json.loads(res)['events'] == counter['kept']
                base.update(res)
                if task == 'AS5':
                    verify.update(res)
                frames = json.loads(res)['frames']
                data = raw.load(task, unit)
                bins = summarize(data, launch)
                assert abs(len(bins)/4-len(frames)/2) <= 1.
                predictions = infer(frames, bins)
                n = len(frames)//2
                np.testing.assert_equal(predictions[:n], infer(frames[:n], bins[:n*2]))
                fixed.update(predictions.astype('<c16').tobytes())
                outputs[task, unit] = predictions
            print('Replayed', len(outputs), flush=True)
    assert verify.hexdigest() == old['frames']
    store('horizontal_lock.json', dict(source=old['frames'], allBaseline=base.hexdigest(),
        predictions=fixed.hexdigest(), prefixChecks=len(outputs), files={k:digest(
        (HERE/k).read_bytes().replace(b'\r\n', b'\n')) for k in ('HORIZONTAL.md','horizontal.py',
        'lock.json','../../pressure_onset/lift_motion/lock.json')}))
    return outputs


def evaluate(outputs):
    groups = defaultdict(list)
    for (task, unit), vectors in outputs.items():
        labels = marks.labels(task, unit)
        secs = (np.rint(labels[:, 0]*1000)-round(labels[0, 0]*1000))/1000
        for i, h in enumerate(np.diff(labels[:, 3])):
            key = 'stairs' if task == 'AS4' else 'lift' if abs(h) >= 2.5 else 'adjacent'
            begin, end = int(np.floor(2*secs[i])), int(np.floor(2*secs[i+1]))
            true = np.linalg.norm(labels[i+1, 1:3]-labels[i, 1:3])
            assert key != 'lift' or true == 0
            groups[key].append((true, vectors[begin:end]))
    result = {}
    for key in ('lift', 'adjacent', 'stairs'):
        rows = groups[key]
        error = np.array([np.abs(np.abs(d.sum(axis=0))-t) for t, d in rows])
        v = np.abs(np.concatenate([d for _, d in rows]))
        result[key] = dict(intervals=len(rows), frames=len(v),
            meanDistanceErrorMetres=error.mean(axis=0).round(5).tolist(),
            medianDistanceErrorMetres=np.median(error, axis=0).round(5).tolist(),
            aboveThreeMetres=(error > 3).sum(axis=0).tolist(),
            aboveFiveMetres=(error > 5).sum(axis=0).tolist(),
            jumpsAboveOnePointFiveMetres=(v > 1.5).sum(axis=0).tolist(),
            maxJumpMetres=v.max(axis=0).round(5).tolist(),
            improvedIntervals=(error < error[:, [0]]-1e-7).sum(axis=0).tolist(),
            worseIntervals=(error > error[:, [0]]+1e-7).sum(axis=0).tolist())
    assert [result[k]['intervals'] for k in ('lift','adjacent','stairs')] == [24, 48, 728]
    return dict(developmentOnly=True, independentTrial=False, deployed=False,
                order=['original','immediateStop','restoreAtBrake'], result=result)


if __name__ == '__main__':
    trajectories = predict()
    summary = evaluate(trajectories)
    store('horizontal.json', summary)
    print(json.dumps(summary))
