"""Fresh local replay of existing NIST development streams. Never stores raw events."""
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
from subprocess import run

import numpy as np

from perfloc_source import reference, inspect_development as dev
from perfloc_track import raw, marks
from pressure_onset.lift_motion import play
from ..lift_imu_evidence import horizontal
from ..lift_imu_evidence.detector import summarize
from .model import infer, NAMES
from ..brake_return import run as previous
from ..brake_return.model import infer as old

HERE = Path(__file__).resolve().parent


def read(file):
    return json.loads(file.read_text('utf8'))


def store(name, data):
    path = HERE/name
    text = json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2)+'\n'
    if path.exists():
        if text != path.read_text('utf8'):
            raise ValueError('Different fixed output')
    else:
        with path.open('x', encoding='utf8', newline='\n') as f:
            f.write(text)


def code():
    return {k:play.digest(HERE/k) for k in (
        'PLAN.md', 'model.py', 'run.py', '../brake_return/lock.json',
        '../brake_return/report.json', '../lift_imu_evidence/horizontal_lock.json',
        '../lift_imu_evidence/horizontal.json', '../lift_imu_evidence/horizontal.py',
        '../lift_imu_evidence/detector.py', '../../pressure_onset/lift_motion/replay.mjs')}


def predict():
    v = read(previous.HERE/'lock.json')
    if previous.code() != v['files']:
        raise ValueError('Prior source changed')
    oldhash = sha256()
    known = read(horizontal.HERE/'horizontal_lock.json')
    if not all(play.digest(horizontal.HERE/k) == v for k, v in known['files'].items()):
        raise ValueError('Control changed')
    if read(horizontal.HERE/'lock.json')['files'] != horizontal.script():
        raise ValueError('Inertial detector changed')
    if read(play.HERE/'lock.json')['source'] != play.version():
        raise ValueError('Speed source changed')
    files = code()
    outputs = {}
    verify = sha256()
    prev = sha256()
    current = sha256()
    nframes = 0
    unavailable = 0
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
                packet = json.loads(res)
                if packet['events'] != counter['kept']:
                    raise ValueError('Input counts differ')
                verify.update(res)
                frames = packet['frames']
                bins = summarize(raw.load(task, unit), launch)
                if abs(len(bins)/4-len(frames)/2) > 1.:
                    raise ValueError('Incompatible sensor times')
                control = horizontal.infer(frames, bins)
                prev.update(control.astype('<c16').tobytes())
                met = old(frames,bins)
                oldhash.update(met.tobytes())
                estimates = infer(frames, bins)
                np.testing.assert_equal(estimates[0][:,0],control[:,0])
                np.testing.assert_equal(estimates[0][:,1],met[:,4])
                n = len(frames)//2
                for x,y in zip(estimates,infer(frames[:n], bins[:n*2]),strict=True):
                    np.testing.assert_equal(x[:n],y)
                    if not np.isfinite(x).all():
                        raise ValueError('Invalid prediction')
                    current.update(x.tobytes())
                unavailable += sum(int(frame[1]=='missing') for frame in frames)
                nframes += len(frames)
                outputs[task, unit] = estimates
                print('Replayed', len(outputs), 'streams', flush=True)
    if verify.hexdigest() != known['allBaseline'] or prev.hexdigest() != known['predictions']:
        raise ValueError('Control predictions do not match')
    if oldhash.hexdigest() != v['predictions']:
        raise ValueError('Prior predictions changed')
    if files != code():
        raise ValueError('Model changed during replay')
    store('lock.json', dict(source=verify.hexdigest(), control=prev.hexdigest(),
          predictions=current.hexdigest(), streams=len(outputs), prefixChecks=len(outputs),
          frames=nframes, missingFrames=unavailable, files=files))
    return outputs


if __name__ == '__main__':
    estimates = predict()
    from .score import evaluate
    report = evaluate(estimates)
    store('report.json', report)
    print('Complete')
