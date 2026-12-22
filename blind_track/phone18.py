"""IPIN 2018 blind phone replay. Training surveys and a single launch only.

No validation, archive or score readers. No query Wi-Fi/BLE, receiver identifiers,
later labels or marker times. The raw stream must use the recorder's receipt clock.
"""
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
from threadpoolctl import threadpool_limits

from heldout_sources import ipin2018 as release
from magnetic_visits import replay as mag
from radio_shadow import live_check
from recorder_channels import replay as rec
from route_transfer import field, infer, online_check, train
from signal_match import extract
from step_vector.run import vector

ROOT = Path(__file__).resolve().parents[1]
VISIT = '4e8708ac82b5623b29c9f3f48db2a47955fc8fb74048cba40a659fc1d9778543'
ROUTE = '6a9ece47ca265c0192601e7daef5ad016f32579599c30c5659ebcdb2b2376685'
LAUNCH = re.compile(rb'^POSI;[^\r\n]*', re.M)
SENSORS = re.compile(rb'^(?:ACCE|GYRO|PRES|GNSS|AHRS|MAGN);[^\r\n]*', re.M)


class Unsupported(ValueError):
    """Unavailable profile. Count missing predictions as failures in scoring."""


@dataclass(frozen=True, repr=False)
class Bank:
    origin: np.ndarray
    levels: np.ndarray
    visits: tuple
    grid: tuple
    visit_models: dict
    route_models: dict


def version():
    """Freeze the training survey, parsed signals, model binaries and inference code."""
    names = (
        'blind_track/phone18.py heldout_sources/ipin2018.py tracking/source.py '
        'heading_drift/run.py paired/compare.py step_vector/run.py compass/train.py '
        'recovery/beam.py floors/model.py signal_match/extract.py signal_match/features.py '
        'magnetic_visits/locate.py magnetic_visits/replay.py visit_signal/pool.py '
        'visit_signal/train.py visit_signal/training.json visit_signal/predict.py '
        'radio_shadow/phone.py radio_shadow/live_check.py radio_shadow/live.py '
        'signal_sequence/prepare.py signal_sequence/history.py signal_sequence/early.py '
        'sequence_match/samples.py route_transfer/field.py route_transfer/train.py '
        'route_transfer/training.json route_transfer/infer.py route_transfer/online.py '
        'route_transfer/online_check.py')
    source = rec.signature() | {name: train.digest(ROOT / name) for name in names.split()}
    survey = {f.name: train.digest(f) for f in sorted((release.SITE / 'train').glob('train-*.npz'))}
    signals = {k: v for k, v in train.p.ready().items() if k.startswith('2018-train-')}
    if len(survey) != 22 or len(signals) != 22:
        raise ValueError('Incomplete 2018 survey')
    return dict(source=source, archive=release.SHA256, survey=survey, signals=signals,
                weights=dict(visit=train.digest(mag.train.MODEL), route=train.digest(train.FILE)))


def prepare():
    """Load only the 22 training walks and the previously trained motion scorers."""
    if train.digest(mag.train.MODEL) != VISIT or train.digest(train.FILE) != ROUTE:
        raise ValueError('Frozen visit and route weights required')
    with threadpool_limits(limits=1):
        _, visit = mag.train.trained()
        _, route = train.ready()
        rows = train.p.train('2018', train.p.ready())
        if len(rows) != 22:
            raise ValueError('Incomplete 2018 training data')
        g, _ = rec.geo('2018')
        rec.atlas('2018')
        return Bank(g['origin'].copy(), g['levels'].copy(), mag.locate.survey(rows),
                    field.build(rows), {'motion': visit['motion']}, {'motion': route['motion']})


def _query(blob, start=None):
    if not isinstance(blob, bytes):
        raise TypeError('Expected raw measurement bytes')
    if start is None:
        launch = LAUNCH.search(blob)
        if launch is None:
            raise ValueError('Launch point required')
        pos = release.parse(launch.group())['POSI']
        if len(pos) != 1:
            raise ValueError('Invalid first launch')
        start = pos[0]
    start = np.array(start, dtype=float, copy=True)
    if (start.shape != (4,) or not np.isfinite(start).all() or abs(start[1]) > 90
            or abs(start[2]) > 180 or not start[3].is_integer()):
        raise ValueError('Expected launch [time, latitude, longitude, floor]')
    sensors = b'\n'.join(SENSORS.findall(blob))
    data = release.parse(sensors)
    del data['POSI']
    magnetic = extract.parse(sensors, '2018')['MAGN']
    return start, data, magnetic


def predict(bank, blob, start=None):
    """Return the phone comparator and online drift correction on the same 2 Hz grid."""
    s, data, magnetic = _query(blob, start)
    if s[3] not in bank.levels:
        raise Unsupported('Launch floor unavailable in survey')
    if any(not len(data[k]) for k in ('ACCE', 'GYRO')):
        raise Unsupported('Missing inertial stream')
    with threadpool_limits(limits=1):
        raw, a = rec.sensors(data, True, True)
        off, _ = rec.sensors(data, False, True)
        o, d, gps, _ = rec.trace('2018', s, raw, a)
        _, quiet, rotation, _ = rec.trace('2018', s, off, a)
        # The GPS clock can extend beyond the inertial clock. Never backfill
        # an unavailable comparison or extrapolate past the common interval.
        t = quiet['t']
        n = len(t)
        np.testing.assert_array_equal(t, d['t'][:n])
        np.testing.assert_array_equal(gps[:n, 2], rotation[:, 2])
        v = vector(rec.variants(o, d, a)[0]['direct'])[:n]
        signal = mag.locate.signal(t, data['ACCE'], magnetic)
        visits = mag.locate.positions(signal, v, rotation[:, 2], bank.visits, bank.visit_models)
        base, _ = live_check.live(gps[:n], rotation, v, visits)
        ranks = infer.rank(mag.locate.clean(signal), v, base[:, 2], bank.grid, bank.route_models, False)
        view, _ = online_check.replay('phone', base, v, ranks)
    return dict(t=t, start=s, origin=bank.origin.copy(), base=base, view=view)
