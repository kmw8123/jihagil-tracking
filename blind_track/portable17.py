"""Frozen IPIN 2017 replay from a survey and one anonymous measurement stream.

No validation or scoring readers, network requests, or writes. The site, start
and sensor profile are given (gyro availability is inferred from the feed).
Do not treat a prefix before a device's first gyro packet as a no-gyro phone.
"""
from dataclasses import dataclass
from pathlib import Path
import re
from types import MappingProxyType
from zipfile import ZipFile

import numpy as np
from threadpoolctl import threadpool_limits

from heldout_sources import ipin2017 as release
from route_transfer import combined, field, infer, site17, train
from signal_sequence import history

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = '6a9ece47ca265c0192601e7daef5ad016f32579599c30c5659ebcdb2b2376685'
LAUNCH = re.compile(rb'^POSI;[^\r\n]*', re.M)
SENSORS = re.compile(rb'^(?:ACCE|GYRO|PRES|GNSS|AHRS|MAGN|WIFI);[^\r\n]*', re.M)
SURVEY = re.compile(rb'^(?:POSI|PRES);[^\r\n]*', re.M)


class Unsupported(ValueError):
    """No compatible frozen sensor profile. Count as missing, never drop a walk."""


@dataclass(frozen=True, repr=False)
class Bank:
    geometry: dict
    links: dict
    axis: object
    slots: MappingProxyType
    atlas: tuple
    keys: list
    landmarks: dict
    multiple: bool
    models: dict


def version():
    """Repository-relative fingerprints, plus the two off-repository inputs."""
    sources = site17.version()
    for name, value in combined.version().items():
        path = (train.HERE / name).resolve().relative_to(ROOT).as_posix()
        sources[path] = value
    for path in ('blind_track/portable17.py', 'compass/features.py', 'compass/train.py',
                 'recovery/refresh.py', 'recovery/beam.py', 'paired/landings.py',
                 'paired/compare.py', 'paired/validation_xy.json', 'heading_drift/compare.py',
                 'heading_drift/run.py'):
        sources[path] = train.digest(ROOT / path)
    return dict(source=sources, archive=release.SHA256, weights=WEIGHTS)


def _train(site):
    """Rebuild the survey dictionary in acquisition order, entirely in memory."""
    if site not in site17.SITES:
        raise ValueError('Unknown training site')
    package = release.ROOT / (release.PACKAGE + '.zip')
    release.verify(package)
    prefix = release.BASE + release.FOLDERS['train'] + 'logfile_' + site + '_'
    with ZipFile(package) as archive:
        files = sorted(k for k in archive.namelist() if k.startswith(prefix) and k.endswith('.txt'))
        if len(files) != release.COUNTS['train'][site] or len(files) != len(set(files)):
            raise ValueError('Incomplete training data')
        refs = []
        for name in files:
            labels = release.parse(b'\n'.join(SURVEY.findall(archive.read(name))))
            refs.append((labels['POSI'], labels['PRES']))
        g, links, _ = site17.geometry(refs)
        axis = site17.field(g, site17.segments([y for y, _ in refs], g['origin']))
        slots = {}
        rows = [site17.build(archive.read(name), True, slots, g, links, axis) for name in files]
    return g, links, axis, MappingProxyType(slots), rows


def prepare(site):
    """Read only the official local training survey and the pinned trained model."""
    if site not in site17.SITES:
        raise ValueError('Unknown training site')
    if train.digest(train.FILE) != WEIGHTS:
        raise ValueError('Frozen route weights required')
    with threadpool_limits(limits=1):
        _, models = train.ready()
        g, links, axis, slots, rows = _train(site)
        atlas = field.build(rows)
        keys = history.channels(rows)
        markers = history.join([history.marker(w, keys) for w in rows])
        multi = len(np.unique(markers['floor'])) > 1
        return Bank(g, links, axis, slots, atlas, keys, markers, multi, models)


def _query(blob, start):
    # Select exactly one launch before invoking any numeric parser. The sensor
    # allowlist excludes even malformed or masked subsequent POSI records.
    if not isinstance(blob, bytes):
        raise TypeError('Expected raw measurement bytes')
    if start is None:
        first = LAUNCH.search(blob)
        if first is None:
            raise ValueError('Launch point required')
        launch = release.parse(first.group())['POSI']
        if len(launch) != 1:
            raise ValueError('Invalid first launch')
        start = launch[0]
    start = np.asarray(start, dtype=float)
    if (start.shape != (4,) or not np.isfinite(start).all() or abs(start[1]) > 90 or
            abs(start[2]) > 180 or not start[3].is_integer()):
        raise ValueError('Expected launch [time, latitude, longitude, floor]')
    first = ('POSI;%.17g;0;%.17g;%.17g;%.17g;\n' % tuple(start)).encode('ascii')
    sensors = b'\n'.join(SENSORS.findall(blob))
    if b'ACCE;' not in sensors:
        raise Unsupported('No accelerometer stream')
    return first + sensors, start


def predict(bank, blob, start=None):
    """Return the speed-bounded comparator and full handoff display at 2 Hz.

    If supplied separately, start overrides every POSI line. Each call starts
    afresh and never grows the bank's receiver dictionary.
    """
    query, launch = _query(blob, start)
    if launch[3] not in bank.geometry['levels']:
        raise Unsupported('Launch floor unavailable in survey')
    if b'\nGYRO;' not in query and bank.multiple:
        from transfer17.combined import Classifier
        if not np.array_equal(Classifier('field_rss').classes_, bank.geometry['levels']):
            raise Unsupported('No compatible no-gyro classifier for these floors')
    with threadpool_limits(limits=1):
        w = site17.build(query, False, bank.slots, bank.geometry, bank.links, bank.axis)
        s, v = w['s'], w['v']
        proposals = infer.rank(w, v, s[:, 2], bank.atlas, bank.models, True)
        enabled = bank.multiple and not bool(w['gyro'])
        view = combined.project(w, dict(s=s, v=v, **proposals), 'external',
                                bank.keys, bank.landmarks, enabled)
    return dict(t=w['t'], base=s, view=view, origin=w['origin'].copy(), start=w['start'])
