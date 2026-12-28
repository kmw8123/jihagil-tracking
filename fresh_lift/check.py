"""Post-hoc functional parity on all changed events, no reference labels."""
import json
from collections import Counter
from subprocess import Popen, PIPE
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from carry_pressure.export import encode
from lift_causal import package, fusion
from lift_inertial import run, signals, review
from lift_inertial.signals import prep, require
from . import replay
from .replay import HERE


def sources():
    return {k: review.stamp(HERE/k) for k in ('PORT.md', 'check.mjs', 'check.py', 'fresh.mjs',
                                              '../lift_link/detector.mjs', '../lift_causal/portable.mjs',
                                              'lock.json', 'report.json')}


def compare():
    seal = review.read(HERE/'lock.json')
    require(seal['source'] == replay.provenance() and prep.sha(prep.ARCHIVE) == prep.OFFICIAL,
            'Frozen inputs')
    clocks, events = replay.load()
    meta = review.read(package.META)
    files = [str(package.private(meta[k]['name'])) for k in ('inertial', 'pressure')]
    counts = Counter(cases=0, checks=0, reference=0, fresh=0, updates=0)
    max_error = 0.
    with Popen(['node', str(HERE/'check.mjs'), *files], stdin=PIPE, stdout=PIPE,
               text=True, encoding='ascii') as child, ZipFile(prep.ARCHIVE) as z:
        try:
            names = signals.selected(z, signals.order('validation'))
            for name, q, e in zip(names, clocks, events, strict=True):
                if not q[:, 2].any():
                    continue
                raw = replay.sensors(z, name)
                fresh = replay.checked_gate(raw, q)
                if np.array_equal(q, fresh):
                    continue
                child.stdin.write(json.dumps({k: encode(v) for k, v in zip('agp', raw)}) + '\n')
                child.stdin.flush()
                data = json.loads(child.stdout.readline())
                require(data['updates'] == len(q), 'Different delivery clocks')
                counts.update(cases=1, updates=len(q))
                for key, rows in [('reference', q), ('fresh', fresh)]:
                    expected = fusion.replay(rows, e, q[-1, 0], 'observed')['wait']
                    a = np.asarray(expected).reshape(-1, 2)
                    b = np.asarray(data['out'][key]).reshape(-1, 2)
                    np.testing.assert_array_equal(a[:, 1], b[:, 1])
                    max_error = max(max_error, float(np.max(abs(a[:, 0] - b[:, 0]), initial=0)))
                    counts.update({key: len(b), 'checks': 1})
        finally:
            child.stdin.close()
            child.wait(timeout=60)
            child.stdout.close()
        require(child.returncode == 0, 'JS replay failed')
    require(counts['cases'] == seal['support']['changedRecords'] == 3 and
            counts['reference'] - counts['fresh'] == 3 and counts['checks'] == 6 and
            max_error <= 1.e-6, 'Stream disagreement')
    return dict(counts=counts, maxErrorNs=max_error*1.e9, postHoc=True,
                independentTest=False, fieldVerified=False, deployed=False)


if __name__ == '__main__':
    pin = sources()
    with threadpool_limits(limits=1):
        result = compare()
    require(pin == sources(), 'Source changed')
    run.save(HERE/'port.json', dict(source=pin, **result))
    print(result)
