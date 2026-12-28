"""Two paired NIST walks. No simulated clock values or map labels are input."""
from base64 import b64encode
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import struct
from subprocess import Popen, PIPE

import numpy as np

from lift_causal import package
from lift_inertial import review, run
from lift_inertial.signals import require
from perfloc_source import sensors, reference, inspect_development as dev, height
from perfloc_track import raw, marks

HERE = Path(__file__).resolve().parent
TASKS = ('AS4', 'AS5')


def provenance():
    names = ('PLAN.md', 'live.mjs', 'replay.mjs', 'study.py', '../phone_ticks/live.mjs',
             '../door_pressure/efficient.mjs', '../lift_causal/resources.json',
             '../lift_causal/portable.mjs', '../lift_causal/inertial.mjs',
             '../lift_link/detector.mjs', '../carry_pressure/portable.mjs',
             '../perfloc_source/sensors.py', '../perfloc_source/height.py',
             '../perfloc_source/inspect_development.py', '../perfloc_track/marks.py',
             '../perfloc_track/raw.py')
    return {k: review.stamp(HERE/k) for k in names}


def callbacks(stream, initial, pipe):
    # Offset between the two device clocks is estimated once, from the first
    # in-scope event. Neither clock is sorted by subsequent samples.
    origin = None
    last = 0
    observed = {}
    counts = Counter(seen=0, sent=0, pressure=0, dropped=0, adjusted=0, maxShiftNs=0,
                     invalidPressure=0)
    buf = bytearray()

    def submit():
        if buf:
            pipe.write(b64encode(buf).decode('ascii') + '\n')
            buf.clear()

    for item in sensors.iter_events(stream):
        k = item.sensor_type
        if k not in (1,4,6):
            continue
        counts['seen'] += 1
        if k == 6 and not 250 <= item.values[0] <= 1150:
            counts.update(dropped=1, invalidPressure=1)
            continue
        recv = (item.receipt_ms - initial) * 1000000
        if recv < 0:
            counts['dropped'] += 1
            continue
        if origin is None:
            origin = item.event_ns - recv
        t = item.event_ns - origin
        if t <= observed.get(k, -1):
            counts['dropped'] += 1
            continue
        observed[k] = t
        last = max(last, recv, t)
        if last > recv:
            counts['adjusted'] += 1
            counts['maxShiftNs'] = max(counts['maxShiftNs'], last - recv)
        require(0 <= t <= last < 86400e9, 'Inconsistent timebase')
        v = item.values if k != 6 else (item.values[0], 0., 0.)
        buf.extend(struct.pack('<6d', t, last, k, *v))
        counts['sent'] += 1
        counts['pressure'] += int(k == 6)
        if len(buf) >= 48*16384:
            submit()
    submit()
    pipe.write('end\n')
    pipe.flush()
    require(counts['dropped'] + counts['sent'] == counts['seen'], 'Callback count')
    return counts


def predict():
    source = provenance()
    meta = review.read(package.META)
    files = [package.private(meta[k]['name']) for k in ('inertial', 'pressure')]
    digest = sha256()
    walks = {}
    counts = {}
    with reference.archive() as z, Popen(['node', str(HERE/'replay.mjs'), *map(str, files)],
               stdin=PIPE, stdout=PIPE, text=True, encoding='ascii') as proc:
        streams = dev.index(z)
        try:
            for task in TASKS:
                for unit in raw.DEVICES:
                    initial = round(marks.start(task, unit)[0] * 1000)
                    proc.stdin.write('start\n')
                    q = callbacks(z.read(streams[task, raw.MODELS[unit]]), initial, proc.stdin)
                    line = proc.stdout.readline()
                    require(bool(line), 'Missing phone replay')
                    digest.update(line.strip().encode('ascii'))
                    packet = json.loads(line)
                    require(packet['events'] == q['sent'], 'Incomplete pipe')
                    q.update(frames=len(packet['frames']), late=packet['late'])
                    counts.setdefault(task, {})[unit] = q
                    walks[task, unit] = packet['frames']
                    print('Processed', len(walks), q['frames'], flush=True)
        finally:
            proc.stdin.close()
            proc.wait(timeout=90)
            proc.stdout.close()
        require(proc.returncode == 0, 'Node replay failed')
    require(source == provenance() and len(walks) == 8, 'Implementation change')
    seal = dict(source=source, archive=reference.SPEC[1], digest=digest.hexdigest(),
                walks=2, streams=len(walks), counts=counts)
    run.save(HERE/'lock.json', seal)
    return walks, seal


def assess(frames, labels):
    t = np.array([v[0] for v in frames])
    base = np.array([v[1] for v in frames], float)
    h = np.array([v[2] for v in frames], float)
    elapsed = (np.rint(labels[:,0]*1000) - round(labels[0,0]*1000)) / 1000.
    y = labels[:,3]
    require(len(t) > 0 and np.array_equal(t, .5*np.arange(1, len(t)+1)), 'Nonuniform ticks')
    j = np.searchsorted(t, elapsed, side='right') - 1
    m = (j >= 0) & (elapsed - t[j] <= .5) & np.isfinite(h[j])
    b = np.where(m, base[j], np.nan)
    values = np.where(m, h[j], np.nan)
    if np.isfinite(base).any() and np.nanmin(base) <= 3.:
        b[0] = np.nanmin(base)
        values[0] = 0.
    first = (b == b[0]) & np.isfinite(values)
    first[0] = False
    err = np.abs(values - (y-y[0]))
    counts = Counter(markers=len(y)-1, available=int(first.sum()),
                     within1=int(np.count_nonzero(first & (err <= 1.))),
                     directionTicks=sum(int(v[3] != 0) for v in frames),
                     liftTicks=sum(int(bool(v[4])) for v in frames),
                     liftEvents=sum(len(v[4]) for v in frames))
    segments = {'up': Counter(), 'down': Counter()}
    a, z = height.spans(y)
    for i, k in zip(a, z, strict=True):
        d = int(np.sign(y[k]-y[i]))
        part = segments['up' if d > 0 else 'down']
        visible = bool(b[i] == b[k] and np.isfinite(values[[i,k]]).all())
        part.update(total=1, heightAvailable=int(visible),
                    heightWithin1=int(visible and abs(values[k]-values[i]-(y[k]-y[i])) <= 1.))
        section = frames[j[i]+1:j[k]+1]
        for key, seq in [('direction',[v[3] for v in section if v[3]]),
                         ('lift',[x for v in section for x in v[4]])]:
            part[key+'Right'] += int(bool(seq) and seq[0] == d)
            part[key+'Wrong'] += int(bool(seq) and seq[0] != d)
            part[key+'Missing'] += int(not seq)
            part[key+'OppositeEver'] += int(-d in seq)
    return dict(markers=counts, **segments)


def main():
    walks, seal = predict()
    require(seal == review.read(HERE/'lock.json'), 'Unsealed outputs')
    result = {}
    for (task, unit), row in walks.items():
        result.setdefault(task, {})[unit] = assess(row, marks.labels(task, unit))
    run.save(HERE/'report.json', dict(lock=review.stamp(HERE/'lock.json'), results=result,
                                     reusedDevelopment=True, fieldVerified=False, independentTest=False,
                                     deployed=False))


if __name__ == '__main__':
    main()
