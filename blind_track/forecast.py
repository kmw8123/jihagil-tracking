"""Forecast all records before scoring any. Predictions never enter version control."""
from datetime import datetime, timezone
from unittest.mock import patch
import json
import re
import numpy as np
from . import guard, layout


def no_station_fixes(ev, t, stations, keys, atlas):
    # Identical to the no-reception placeholder in lower18.generate.
    return np.full((len(t), 4), np.nan), 0


def forecast(engine, bank, blob, start, arm):
    try:
        if arm == 'no_seoul':
            # Single-process, serial evaluation. Disable only Seoul's two scorers.
            with patch.object(engine.lower18.timing, 'measurements', no_station_fixes):
                return engine.predict(bank, blob, start), False
        return engine.predict(bank, blob, start), False
    except engine.Unsupported:
        return dict(t=np.empty(0), base=np.empty((0, 3)), view=np.empty((0, 3)),
                    origin=start[1:3], start=start), True


def receipt(path):
    return dict(sha256=guard.fingerprint(path), bytes=path.stat().st_size)


def result(out, name):
    if name not in layout.CASES:
        raise ValueError('Unknown prediction identifier')
    path = out/(name+'.npz')
    r = receipt(path)
    if r != json.loads((out/(name+'.json')).read_text('utf8')):
        raise ValueError('Prediction changed')
    return r


def sealed(out):
    return dict(protocol=guard.fingerprint(guard.LOCK),
                forecasts={k: result(out, k) for k in sorted(layout.CASES)})


def main():
    out = guard.verify()
    out.mkdir(exist_ok=True, parents=True)
    if (out/'sealed.json').exists():
        raise ValueError('All predictions already sealed')
    from . import portable17, phone18, research18
    engines = dict(external=portable17, phone=phone18, research=research18, no_seoul=research18)
    for year, release in layout.PACKAGES.items():
        banks = {}
        with release.archive() as z:
            sites = layout.training_sites(z) if year == '2017' else None
            for i, name, gt in layout.files(year, z):
                start = layout.launch(z, gt)
                site = layout.nearest(sites, start) if sites else 'Nantes'
                blob = b'\n'.join(layout.ROWS.findall(z.read(name)))
                flags = dict(gyro=bool(re.search(rb'^GYRO;', blob, re.M)),
                             pressure=bool(re.search(rb'^PRES;', blob, re.M)))
                gnss = release.parse(b'\n'.join(
                    re.findall(rb'^GNSS;[^\r\n]*', blob, re.M)))['GNSS']
                for arm in layout.ARMS[year]:
                    key = f'{year}-{i:02d}-{arm}'
                    target = out/(key+'.npz')
                    if target.exists():
                        result(out, key)
                        continue
                    engine = engines[arm]
                    if (site, engine) not in banks:
                        banks[site, engine] = engine.prepare(site) if sites else engine.prepare()
                    print(year, 'forecast', i, arm, flush=True)
                    data, missed = forecast(engine, banks[site, engine], blob, start.copy(), arm)
                    if not np.array_equal(data['start'], start):
                        raise ValueError('Different launch')
                    with target.open('xb') as f:
                        np.savez_compressed(f, **data, **flags, gnss=gnss, site=site, unsupported=missed)
                    guard.write(out/(key+'.json'), receipt(target))
    guard.verify()
    lock = sealed(out)
    lock.update(utc=datetime.now(timezone.utc).isoformat(), commit=guard.git('rev-parse', 'HEAD'))
    guard.write(out/'sealed.json', lock)
    print('Sealed all predictions', guard.fingerprint(out/'sealed.json'), flush=True)


if __name__ == '__main__':
    main()
