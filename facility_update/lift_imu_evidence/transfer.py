"""Fixed physics gate on previous AICOS-HAR development phones; no held-out runs."""
from hashlib import sha256
import json
from zipfile import ZipFile

import numpy as np

from lift_inertial import signals, run as existing
from lift_inertial.signals import prep, prior, require
from .detector import summarize, replay
from .run import HERE, digest, script, store, events


def sensor(archive, folder, key, width):
    path = folder+'/'+key+'.txt'
    if path not in archive.NameToInfo:
        return np.empty((0, width)), 0
    block = archive.read(path).replace(b'\r', b'').strip().replace(b'\n', b',')
    rows = np.fromstring(block, sep=',').reshape(-1, width)
    count = len(rows)
    rows = rows[np.all(np.isfinite(rows), axis=1)]
    if key == 'Barometer':
        rows = rows[(250 <= rows[:, 1]) & (rows[:, 1] <= 1150)]
    if len(rows) > 1:
        rows = rows[rows[:, 0] >= np.maximum.accumulate(rows[:, 0])]
    rows[:, 0] *= 1e-9
    return rows, count-len(rows)


def source():
    return {k: digest((HERE/k).read_bytes().replace(b'\r\n', b'\n')) for k in
            ['transfer.py', 'TRANSFER.md', '../../lift_inertial/signals.py',
             '../../vertical_modes/prepare.py', '../../carry_pressure/experiment.py']}


def predict():
    frozen = json.loads((HERE/'lock.json').read_text('utf8'))
    require(script() == frozen['files'], 'Different detector')
    require(prep.sha(prep.ARCHIVE) == prep.OFFICIAL, 'Archive changed')
    code = source()
    result = []
    seal = sha256()
    removed = [0, 0, 0]
    with ZipFile(prep.ARCHIVE) as z:
        names = signals.selected(z, signals.order('validation'))
        require(len(names) == 943, 'Wrong cohort')
        for i, name in enumerate(names):
            root = name.rsplit('/', 1)[0]
            data = {}
            for j, (key, src, w) in enumerate([('ACCE', 'Accelerometer', 4),
                                                ('GYRO', 'Gyroscope', 4),
                                                ('PRES', 'Barometer', 2)]):
                rows, n = sensor(z, root, src, w)
                data[key] = rows
                removed[j] += n
            first = min(a[0, 0] for a in data.values() if len(a))
            last = max(a[-1, 0] for a in data.values() if len(a))
            require(0 <= last-first < 86400, 'Timebase')
            bins = summarize(data, first, last)
            states = replay(bins)
            require(replay(bins[:len(bins)//2]) == states[:len(bins)//2], 'Future input')
            out = np.array(states, dtype='i1').reshape(-1, 4)
            channels = tuple(bool(len(data[k])) for k in ['ACCE', 'GYRO', 'PRES'])
            result.append((out, channels))
            seal.update(bytes(channels)+len(out).to_bytes(4, 'little')+out.tobytes())
            if (i+1) % 200 == 0:
                print('Processed development activities', i+1, flush=True)
    require(source() == code and script() == frozen['files'], 'Changed during replay')
    store('transfer_lock.json', dict(archive=prep.OFFICIAL, code=code, base=digest(
        (HERE/'lock.json').read_bytes().replace(b'\r\n', b'\n')), prefixChecks=len(result),
        predictions=seal.hexdigest(), droppedAccelGyroPressure=removed))
    return result


def evaluate(records):
    _, y, who, _ = prior.rows('validation', prior.assignment())
    truth = existing.directions(y)
    require(len(truth) == 943 and len(set(who)) == 21 and
            len(set(who[truth != 0])) == 3, 'Changed cohort')
    entries = []
    for (out, sensors), direction in zip(records, truth, strict=True):
        elapsed = .25*np.arange(1, len(out)+1)
        entry = (None, int(direction), out, elapsed, len(out)*.25)
        entries.append((sensors, entry))
    lifted = [(s, r) for s, r in entries if r[1]]
    others = [(s, r) for s, r in entries if not r[1]]
    require(len(lifted) == 125 and len(others) == 818, 'Unexpected activities')
    def summarize_group(group):
        result = events([r for s, r in group])
        result['activities'] = result.pop('intervals')
        result['withEachSensor'] = np.sum([s for s, r in group], axis=0).tolist()
        for name in ('pressure', 'pulse', 'departure', 'braking'):
            row = result[name]
            if 'medianFromFirstMarkSeconds' in row:
                row['medianFromStartSeconds'] = row.pop('medianFromFirstMarkSeconds')
                row.pop('medianBeforeNextMarkSeconds')
        return result
    return dict(developmentOnly=True, independentTrial=False, deployed=False,
                lift=summarize_group(lifted), other=summarize_group(others),
                allSensors=summarize_group([(s, r) for s, r in lifted if all(s)]),
                up=summarize_group([(s, r) for s, r in lifted if r[1] == 1]),
                down=summarize_group([(s, r) for s, r in lifted if r[1] == -1]))


if __name__ == '__main__':
    data = predict()
    result = evaluate(data)
    store('transfer.json', result)
    print(json.dumps(result))
