"""Read only the launch when forecasting. Use the two public releases' clocks."""
import re
import numpy as np
from heldout_sources import ipin2017, ipin2018

PACKAGES = {'2017': ipin2017, '2018': ipin2018}
ARMS = {'2017': ('external',), '2018': ('phone', 'research', 'no_seoul')}
CASES = {f'{year}-{i:02d}-{a}' for year, arms in ARMS.items()
         for i in range(1, 8 if year == '2017' else 2) for a in arms}
ROWS = re.compile(rb'^(?:ACCE|GYRO|PRES|GNSS|AHRS|MAGN|WIFI|BLE4);[^\r\n]*', re.M)
TRAIN_MARKERS = re.compile(rb'^POSI;[^\r\n]*', re.M)


def files(year, z):
    release = PACKAGES[year]
    logs = release.split_members(z.namelist())['test']
    for i, name in enumerate(logs, 1):
        if year == '2017':
            if not name.endswith(f'/evaluation_logfile_{i:02d}.txt'):
                raise ValueError('Unexpected trial number')
            gt = release.PACKAGE + f'/03-Evaluation/GT/GT_evaluation_logfile_{i:02d}.csv'
        else:
            gt = release.GT_PATH
        yield i, name, gt


def markers(lines):
    """Seconds, lat, lon, floor. Handle the two different public axis orders."""
    order = None
    for raw in lines:
        line = raw.decode('utf-8-sig').strip().strip(',;')
        if not line or line.startswith(('#', '%')):
            continue
        if order is None and ('timestamp' in line.lower() or 'latitude' in line.lower()):
            continue
        t, a, b, f, *_ = map(float, re.split(r'[;,\s]+', line))
        # IPIN 2018, 03-Evaluation_alternative/evaluate2018.m,
        # indexestoinject. The competition specifies the app epoch in ms.
        if t >= 1e12:
            t = (t - 1515688724000) / 1000.
            if not 0 <= t < 86400:
                raise ValueError('Unexpected release epoch')
        if order is None:
            order = (a > b)
        lat, lon = (a, b) if order else (b, a)
        if not (30 < lat < 55 and -10 < lon < 10 and f.is_integer() and np.isfinite(t)):
            raise ValueError('Unrecognized marker schema or site')
        yield np.array([t, lat, lon, f], float)


def launch(z, gt):
    with z.open(gt) as handle:
        return next(markers(handle))


def training_sites(z):
    names = ipin2017.split_members(z.namelist())['train']
    by_site = {site: [] for site in ipin2017.COUNTS['train']}
    for i, name in enumerate(names):
        site = ipin2017.building_of(f'train-{i:03d}')
        records = b'\n'.join(TRAIN_MARKERS.findall(z.read(name)))
        by_site[site].append(ipin2017.parse(records)['POSI'][:, 1:3])
    return {k: np.concatenate(rows) for k, rows in by_site.items()}


def nearest(sites, start):
    scale = np.array([1., np.cos(np.deg2rad(start[1]))])
    return min(sites, key=lambda k: np.linalg.norm(
        (sites[k] - start[1:3])*scale, axis=1).min())
