"""NIST Four Phones development markers. Never interpolate or infer a floor.

Only start() is a launch input. labels() and normal() belong to scoring after
prediction. Four devices on one trip are paired observations, not four trips.
"""
import atexit
import csv
from functools import lru_cache
from io import BytesIO
from numbers import Integral

import numpy as np

from perfloc_source import reference

TASKS = tuple(f'AS{i}' for i in range(1, 7))
DEVICES = ('LG', 'Samsung', 'Nexus', 'OnePlus')
_HEADER = ('Index', 'Change in Direction of Motion', 'Turn of the Body', 'Notes',
           'Easting (m)', 'Northing (m)', 'Elevation (m)')
_CHANGES = {
    'AS1': ('Start walking backwards', 'Switch to normal walking'),
    'AS2': ('Start side-stepping', 'Switch to normal walking'),
    'AS3': ('Start crawling', 'Stop crawling'),
}


@lru_cache(maxsize=1)
def _source():
    # Verify the official Four Phones archive once per process. No answer cache.
    z = reference.archive()
    atexit.register(z.close)
    return z


def _task(task):
    if isinstance(task, Integral) and not isinstance(task, bool):
        task = f'AS{task}'
    if not isinstance(task, str) or task not in TASKS:
        raise ValueError('Expected a Four Phones development scenario AS1 through AS6')
    return task


def _survey(file):
    # Feeding the CSV reader one line at a time keeps launch reads at index 0.
    rows = csv.reader(line.decode('ascii') for line in file)
    if tuple(next(rows, ())) != _HEADER:
        raise ValueError('Unknown development survey schema')
    for expected, row in enumerate(rows):
        if len(row) != len(_HEADER) or row[0] != str(expected):
            raise ValueError('Nonsequential survey index')
        xyz = tuple(map(float, row[-3:]))
        if not np.isfinite(xyz).all():
            raise ValueError('Invalid marker position')
        yield expected, row[3], xyz


def _uint(file, eof=False):
    value = 0
    for shift in range(0, 64, 7):
        chunk = file.read(1)
        if not chunk:
            if eof and shift == 0:
                return None
            raise ValueError('Truncated DotReading varint')
        byte = chunk[0]
        if shift == 63 and byte > 1:
            raise ValueError('DotReading varint overflow')
        value |= (byte & 127) << shift
        if byte < 128:
            return value
    raise ValueError('DotReading varint overflow')


def _dot(file):
    # Delimited protobuf: field 1 dot_nr, field 2 timestamp in milliseconds.
    length = _uint(file, eof=True)
    if length is None:
        return None
    if not 4 <= length <= 22:
        raise ValueError('Unexpected DotReading size')
    data = file.read(length)
    if len(data) != length:
        raise ValueError('Truncated DotReading')
    raw = BytesIO(data)
    fields = {}
    while raw.tell() < length:
        tag = _uint(raw)
        if tag not in (8, 16) or tag in fields:
            raise ValueError('Unexpected DotReading field')
        fields[tag] = _uint(raw)
    if set(fields) != {8, 16} or not 0 < fields[16] < 2**63:
        raise ValueError('Invalid DotReading')
    return fields[8], fields[16]


def _read(survey, dots, first_only):
    previous = 0
    positions = []
    for idx, _, xyz in _survey(survey):
        dot = _dot(dots)
        if dot is None or dot[0] != idx:
            raise ValueError('Dot number does not match survey index')
        if dot[1] <= previous:
            raise ValueError('Non-increasing device timestamp')
        previous = dot[1]
        point = (previous / 1000., *xyz)
        if first_only:
            return np.asarray(point, dtype=float)
        positions.append(point)
    if not positions or _dot(dots) is not None:
        raise ValueError('Mismatched or empty marker files')
    return np.asarray(positions, dtype=float)


def _description(task):
    return f'Four_Phones/{task}/{task}_Scenario_Description_Four_Phones.csv'


def _records(task, device, first_only):
    task = _task(task)
    if device not in DEVICES:
        raise ValueError('Unknown development device')
    z = _source()
    prefix = f'Four_Phones/{task}/{device}/{task}_'
    name, = [n for n in z.namelist() if n.startswith(prefix) and n.endswith('_Dots_New.pbs')]
    with z.open(_description(task)) as survey, z.open(name) as dots:
        return _read(survey, dots, first_only)


def start(task, device):
    """Read index 0 only. Return [absolute device seconds, east m, north m, height m]."""
    return _records(task, device, True)


def labels(task, device):
    """All observed Nx4 markers including launch and repeated coordinates."""
    return _records(task, device, False)


def _normal(task, rows):
    keep = np.zeros(len(rows), dtype=bool)
    if task not in _CHANGES:
        return keep
    before, after = _CHANGES[task]
    start_idx, = [i for i, note, _ in rows if note == before]
    stop_idx, = [i for i, note, _ in rows if note == after]
    if not 0 < start_idx < stop_idx < len(rows)-1:
        raise ValueError('Invalid maneuver interval')
    for idx in (start_idx, stop_idx):
        if rows[idx][2] != rows[idx+1][2]:
            raise ValueError('Expected repeated point at transition')
    keep[1:start_idx] = True
    keep[stop_idx+2:] = True
    return keep


def normal(task):
    """Conservative ordinary-walking subset for scoring only.

    Exclude launch, each explicit change marker and its repeated coordinate,
    and all markers between the two changes. AS4 stairs, AS5 elevator and
    AS6 cart have no separately delimited ordinary-walking subset.
    """
    task = _task(task)
    with _source().open(_description(task)) as file:
        return _normal(task, list(_survey(file)))
