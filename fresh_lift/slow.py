"""Sensitivity only. Hold out pressure readings, do not synthesize sensor values."""
from collections import Counter
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from lift_causal import clock
from lift_inertial import run, review, signals
from lift_inertial.signals import prep, require
from . import replay
from .replay import HERE
from .score import report


def limit(p):
    # Keep the original sensor clock boundaries. The clock ignores nonpositive
    # pressures, so invalidating a value cannot become an observed reading.
    out = p.copy()
    kept = np.flatnonzero(p[:, 1] > 0)
    seconds = np.floor(p[kept, 0])
    out[kept[1:][np.diff(seconds) == 0], 1] = 0.
    return out


def project(p, received):
    require(prep.sha(prep.ARCHIVE) == prep.OFFICIAL, 'AICOS source mismatch')
    model = clock.pressure_model()
    count = Counter(records=len(p), touched=0, approved=0, kept=0,
                    changedRecords=0, validBefore=0, validAfter=0)
    old, new = [], []
    with ZipFile(prep.ARCHIVE) as z:
        names = signals.selected(z, signals.order('validation'))
        for name, q, t in zip(names, p, received, strict=True):
            if not q[:, 1].any():
                require(not q[:, 2].any(), 'Invalid pressure support')
                old.append(q)
                new.append(q)
                continue
            a, g, full = replay.sensors(z, name)
            throttle = limit(full)
            r, times = clock.timeline(a, g, throttle, model)
            np.testing.assert_array_equal(times, t)
            np.testing.assert_array_equal(q[:, 0], r[:, 0])
            require((q[:, 1] >= r[:, 1]).all(), 'Added pressure support')
            fresh = replay.checked_gate((a, g, throttle), r)
            n = int(np.count_nonzero(r[:, 2]))
            k = int(np.count_nonzero(fresh[:, 2]))
            count.update(touched=1, approved=n, kept=k, changedRecords=int(n != k),
                         validBefore=int(np.count_nonzero(q[:, 1])),
                         validAfter=int(np.count_nonzero(r[:, 1])))
            if count['touched'] % 100 == 0:
                print('Processed pressure-bearing records', count['touched'], flush=True)
            old.append(r)
            new.append(fresh)
    require(count['touched'] == 443 and count['validBefore'] == 115499, 'Pressure coverage')
    return (old, new), count


def main():
    pin = dict(original=replay.provenance(), code=review.stamp(HERE/'slow.py'))
    with threadpool_limits(limits=1):
        q, events = replay.load()
        observed = review.read(HERE/'lock.json')
        require(observed['source'] == pin['original'], 'Different reference')
        _, received, digest = clock.clocks()
        require(digest == review.read(replay.base.FROZEN)['clock'], 'Wrong clock')
        streams, stats = project(q, received)
        predictions, proof = replay.evaluate(streams, events)
        require(pin == dict(original=replay.provenance(), code=review.stamp(HERE/'slow.py')),
                'Implementation changed')
        run.save(HERE/'slow-lock.json', dict(source=pin, reference=False,
                                            onePerSecond=True, support=stats, **proof))
        report(predictions, 'slow-lock.json', 'slow.json')


if __name__ == '__main__':
    main()
