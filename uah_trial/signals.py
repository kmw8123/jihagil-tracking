"""Causal scan events; interpolation is available for surveys only."""
from concurrent.futures import ProcessPoolExecutor
import re
import numpy as np
from . import survey as sv

FOLDER = sv.LOCAL/'radio'


def capture(sensor, t):
    narrow = b'\n'.join(re.findall(rb'^(?:WIFI|MAGN);[^\r\n]*', sensor, re.M))
    ids = {}
    raw, _ = sv.site17.packets(narrow, ids, True)
    mag = sv.site17.extra(narrow, '2018')['MAGN']
    r = sv.site17.compress(raw, mag)
    # Compact pseudonyms only for matching between scans. Never export them.
    token = np.array([int(key[1][:16],16) for key in ids], dtype='uint64')
    stamp = r['time']
    keep = (stamp > t[0]-.5) & (stamp <= t[-1]) & (r['age'] < 6.) & (r['db'] > -102.)
    slots = r['source'][keep]
    return dict(tick=np.searchsorted(t, stamp[keep]), token=token[slots],
                rss=r['db'][keep], age=r['age'][keep]+t[np.searchsorted(t, stamp[keep])]-stamp[keep])


def path(pair):
    sv.member(pair)
    return FOLDER/('%d_%d.npz'%pair)


def prepare(pair):
    with sv.data() as z:
        raw = z.read(sv.member(pair))
    y = sv.port.release.parse(b'\n'.join(sv.port.LAUNCH.findall(raw)))['POSI']
    sensor = sv.convert.query(raw)
    end = max(float(r) for r in re.findall(rb'^(?:ACCE|GYRO|PRES|GNSS);([^;]+);',sensor,re.M))
    t = y[0,0]+.5*np.arange(1, int(2*(end-y[0,0]))+1)
    a = capture(sensor, t)
    np.savez(path(pair), t=t, mark=y, **a)
    print('Training scans', pair, len(np.unique(a['tick'])), len(np.unique(a['token'])), flush=True)
    return path(pair).name, sv.train.digest(path(pair))


def sig():
    return [sv.train.digest(sv.HERE/n) for n in ('signals.py','convert.py','survey.py')]


def load(pair):
    meta = sv.train.jsonfile(FOLDER/'meta.json')
    file = path(pair)
    if sig() != meta['source'] or sv.train.digest(file) != meta['files'][file.name]:
        raise ValueError('Rebuild training scans')
    with np.load(file,allow_pickle=False) as f:
        return dict(f)


if __name__ == '__main__':
    sv.private(FOLDER)
    source = sig()
    with ProcessPoolExecutor(max_workers=3) as pool:
        files = dict(pool.map(prepare,sv.ALL))
    if source != sig():
        raise ValueError('Adapter changed')
    sv.train.dump(FOLDER/'meta.json', dict(files=files,source=source))
