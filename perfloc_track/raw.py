"""Build a private, label-free cache of NIST's four-device development survey."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from perfloc_source import inspect_development as dev, reference, sensors


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(os.environ.get('LOCALAPPDATA', Path.home() / '.cache')) / 'Jihagil' / 'perfloc-dev01'
TASKS = dev.SCENARIOS
MODELS = {'LG': 'LG G4', 'Samsung': 'Samsung Galaxy S6',
          'Nexus': 'Motorola Nexus 6', 'OnePlus': 'OnePlus 2'}
DEVICES = tuple(MODELS)
ORDER = ('AS4', 'AS5', 'AS1', 'AS3', 'AS6', 'AS2')
CHANNELS = {1: 'ACCE', 4: 'GYRO', 6: 'PRES', 2: 'MAGN', 11: 'AHRS'}


def digest(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def version():
    names = ('perfloc_track/raw.py', 'perfloc_source/reference.py', 'perfloc_source/stage.py',
             'perfloc_source/sensors.py', 'perfloc_source/inspect_development.py',
             'perfloc_source/channels.json')
    return {'archive': reference.SPEC[1]} | {
        n: hashlib.sha256((ROOT / n).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        for n in names}


def _private(file):
    if (OUT.resolve().is_relative_to(ROOT) or OUT.is_symlink() or file.is_symlink()
            or file.resolve().parent != OUT.resolve()):
        raise ValueError('Expected a private development cache outside this repository')
    return file


def path(task, device):
    if task not in TASKS or device not in DEVICES:
        raise ValueError('Unknown development stream')
    return _private(OUT / f'{task}-{device}.npz')


def expected(task, device):
    counts = json.loads(dev.OUTPUT.read_text('utf8'))['by_scenario_device'][task][MODELS[device]]
    return {key: counts[dev.CHANNELS[k]] for k, key in CHANNELS.items()}


def validate(data, sizes):
    if set(data) != set(CHANNELS.values()):
        raise ValueError('Unexpected sensor key')
    for k, a in data.items():
        if (a.shape != (sizes[k], 2 if k == 'PRES' else 4) or a.dtype != np.float64
                or not np.isfinite(a).all() or (np.diff(a[:, 0]) < 0).any()):
            raise ValueError('Malformed channel or inconsistent counts')


def convert(events, sizes):
    """Preserve arrival order, clipping small receipt jitter forward only."""
    data = {k: np.empty((n, 2 if k == 'PRES' else 4), dtype=np.float64)
            for k, n in sizes.items()}
    pos = dict.fromkeys(sizes, 0)
    last = corrected = max_delay = 0
    for e in events:
        key = CHANNELS.get(e.sensor_type)
        if key is None:
            continue
        if e.receipt_ms < last:
            corrected += 1
            max_delay = max(max_delay, last - e.receipt_ms)
            if max_delay > 1000:
                raise ValueError('App clock moved backwards by more than one second')
        last = max(last, e.receipt_ms)
        x = e.values
        if key == 'AHRS':
            x = tuple(-u for u in x[:3]) if len(x) >= 4 and x[3] < 0 else x[:3]
        i = pos[key]
        if i >= sizes[key]:
            raise ValueError('Excess sensor samples')
        data[key][i] = (last / 1000., *x)
        pos[key] = i + 1
    if pos != sizes:
        raise ValueError('Incomplete sensor samples')
    validate(data, sizes)
    return data, dict(corrected=corrected, max_delay_ms=max_delay)


def _publish(target, writer):
    """Publish a complete file atomically without replacing an existing cache."""
    _private(target)
    with NamedTemporaryFile(dir=OUT, delete=False) as f:
        tmp = Path(f.name)
    try:
        with tmp.open('wb') as f:
            writer(f)
        os.link(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def _store(target, obj):
    raw = (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + '\n').encode('utf8')
    if not target.exists():
        _publish(target, lambda f: f.write(raw))
    if _private(target).read_bytes() != raw:
        raise ValueError('Existing cache manifest differs')


def _record(task, device, src):
    file = path(task, device)
    meta = json.loads(_private(file.with_suffix('.json')).read_text('utf8'))
    if (meta['source'] != src or meta['file'] != file.name or meta['counts'] != expected(task, device)
            or digest(file) != meta['sha256']):
        raise ValueError('Changed development cache')
    return meta


def load(task, device):
    """Available as soon as this case's sidecar has been published."""
    meta = _record(task, device, version())
    with np.load(path(task, device), allow_pickle=False) as f:
        data = dict(f)
    validate(data, meta['counts'])
    return data


def _manifest():
    src = version()
    files = {}
    for task in TASKS:
        for device in DEVICES:
            meta = _record(task, device, src)
            files[meta['file']] = {k: meta[k] for k in ('sha256', 'counts', 'jitter')}
    return dict(source=src, files=files)


def ready():
    """Require all 24 files, their original sources, and the sealed manifest."""
    meta = json.loads(_private(OUT / 'manifest.json').read_text('utf8'))
    if _manifest() != meta:
        raise ValueError('Changed cache manifest')
    return meta


def _worker(device):
    src = version()
    with reference.archive() as z:
        streams = dev.index(z)
        for task in ORDER:
            file = path(task, device)
            sidecar = file.with_suffix('.json')
            if not sidecar.exists():
                counts = expected(task, device)
                data, jitter = convert(sensors.iter_events(z.read(streams[task, MODELS[device]])), counts)
                if file.exists():
                    # A previous process may have stopped just after publishing the NPZ.
                    with np.load(file, allow_pickle=False) as old:
                        if set(old.files) != set(data) or any(
                                old[k].dtype != a.dtype or not np.array_equal(old[k], a)
                                for k, a in data.items()):
                            raise ValueError('Conflicting private cache')
                else:
                    _publish(file, lambda f: np.savez_compressed(f, **data))
                _store(sidecar, dict(file=file.name, source=src, counts=counts,
                                     sha256=digest(file), jitter=jitter))
            load(task, device)
            print(task, device, 'verified', flush=True)


def main():
    src = version()
    _private(OUT / 'manifest.json')
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(_worker, DEVICES))
    if src != version():
        raise ValueError('Source changed during processing')
    _store(OUT / 'manifest.json', _manifest())
    print('Verified files', len(ready()['files']))


if __name__ == '__main__':
    main()
