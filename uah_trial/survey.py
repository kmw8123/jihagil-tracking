"""Build reference-only geometry and Wi-Fi slots. No evaluation log or GT reader."""
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from zipfile import ZipFile
import os
import re
import numpy as np
from blind_track import portable17 as port
from route_transfer import site17, field, infer, train, combined
from history_rank import ipin16_source as src, train as ranker, estimator
from tracking.motion import median_pressure
from tracking.filter import fixes
from . import convert

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LOCAL = Path(os.environ.get('LOCALAPPDATA', Path.home()/'.cache'))/'Jihagil'/'uah16'
BASE = '2016_IPIN_Competition_Track03/'
TRAIN = BASE+'01-Logifles/01-Training/logfile_UAH_'
ROUTES = (1, 2, 4)
ALL = tuple((r, h) for r in ROUTES for h in (3, 4))


def data():
    src.stage()
    return ZipFile(src.OUT/src.NAME)


def private(folder):
    if not folder.is_absolute() or folder.resolve().is_relative_to(ROOT) or folder.resolve() != folder:
        raise ValueError('Keep private data outside the project')
    folder.mkdir(exist_ok=True, parents=True)
    if folder.resolve() != folder:
        raise ValueError('Unexpected link')


def member(pair):
    if pair not in ALL:
        raise ValueError('Only official survey data')
    return TRAIN+'R%d_S%d.txt'%pair


def split(omit):
    if omit is not None and omit not in ROUTES:
        raise ValueError('Unknown training route')
    return tuple(x for x in ALL if x[0] != omit), tuple(x for x in ALL if x[0] == omit)


def coalesce(blob, origin):
    # Only the training radio atlas requires one marker per 500 ms cursor.
    # Geometry and scoring use the complete set of measured markers.
    marker = port.LAUNCH.findall(blob)
    y = port.release.parse(b'\n'.join(marker))['POSI']
    if len(marker) != len(y) or len(y) < 2 or np.any(np.diff(y[:, 0]) <= 0):
        raise ValueError('Bad marker clock')
    k = np.floor((y[:, 0]-y[0, 0])*2.+1.e-10).astype(int)
    keep = np.r_[True, np.diff(k)>0]
    d = np.linalg.norm(np.diff(site17.xy(y, origin), axis=0), axis=1)
    if np.any((~keep[1:]) & ((d >= 1.) | (np.diff(y[:, 3]) != 0))):
        raise ValueError('Conflicting training observations')
    if keep.all():
        return blob
    it = iter(keep)
    return port.LAUNCH.sub(lambda m: m.group() if next(it) else b'', blob)


@dataclass(repr=False)
class Site:
    g: dict
    links: dict
    axis: tuple
    slots: object
    rows: list
    info: dict
    atlas: tuple


def fit(archive, omit=None):
    pairs, _ = split(omit)
    refs = []
    for pair in pairs:
        selected = port.SURVEY.findall(archive.read(member(pair)))
        raw = port.release.parse(b'\n'.join(selected))
        refs.append((raw['POSI'], raw['PRES']))
    g, links, info = site17.geometry(refs)
    # Public plans have four floors even if an entire floor lacks a training walk.
    # Do not invent a Wi-Fi reference or a connector on an unvisited floor.
    if not set(g['levels']).issubset(range(4)):
        raise ValueError('Unknown level')
    g['levels'] = np.arange(4, dtype=float)
    axis = site17.field(g, site17.segments([y for y, _ in refs], g['origin']))
    slots = {}
    rows = []
    for pair in pairs:
        blob = convert.training(archive.read(member(pair)))
        slim = coalesce(blob, g['origin'])
        rows.append(site17.build(slim, True, slots, g, links, axis))
    info.update(walks=len(rows), markers=sum(len(y) for y,_ in refs),
                atlas_markers=sum(len(w['mark']) for w in rows),
                wifi=sum(len(w['time']) for w in rows),
                frames=sum(len(w['t']) for w in rows))
    return Site(g, links, axis, MappingProxyType(slots), rows, info, field.build(rows))


def inputs(site, blob, launch):
    # Never infer a launch point from a subsequent POSI line.
    if launch is None:
        raise ValueError('An explicit launch is required')
    safe = convert.query(blob)
    if port.LAUNCH.search(safe):
        raise ValueError('Position channel in query')
    sensor, start = port._query(safe, launch)
    first = re.search(rb'^GYRO;([^;]+);', sensor, re.M)
    if start[3] not in site.g['levels'] or first is None or float(first[1]) > start[0]+.5:
        raise port.Unsupported('Unsupported device or unknown launch level')
    w = site17.build(sensor, False, site.slots, site.g, site.links, site.axis)
    if set(w) != site17.QUERY:
        raise ValueError('Non-sensor inputs')
    selected = re.findall(rb'^(?:PRES|GNSS);[^\r\n]*', sensor, re.M)
    x = port.release.parse(b'\n'.join(selected))
    w['gps'] = fixes(x, w['t'], start[0], site.g['origin'])
    w['pressure'] = median_pressure(x['PRES'], np.r_[start[0], w['t']])
    return w


def models():
    if train.digest(train.FILE) != port.WEIGHTS:
        raise ValueError('Unexpected grid model')
    return train.ready()[1], ranker.load()


def prior(site, w, supplied):
    grid, rank = supplied
    s, v = w['s'], w['v']
    outputs = {'motion': s}
    observations = {}
    for radio, mode in ((True, 'external'), (False, 'phone')):
        tag = 'wifi' if radio else 'mag'
        r = infer.rank(w, v, s[:, 2], site.atlas, grid, radio)
        view = combined.project(None, dict(s=s, v=v, **r), mode, None, None, False)
        target, gain = estimator.rank(rank, s, view, v, r['z'], r['score'], radio)
        ranked, _ = estimator.adjust(s, view, v, target, gain, .12)
        outputs[tag] = view
        outputs[tag+'_rank'] = ranked
        observations[tag] = r
    return outputs, observations
