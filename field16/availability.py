"""Aggregate sensor availability on the four already-published UAH replays.

No fitting or new tracking. The three receipt-age groups match sensitivity.
Keep individual sensor values, times, IDs and checkpoint locations in memory.
"""
from pathlib import Path
import re

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

from outage import cache
from tracking.train import xy
from uah_trial import plan, radio, release, score, sensitivity, signals, survey as sv


HERE = Path(__file__).resolve().parent
SENSORS = ('ACCE', 'GYRO', 'AHRS', 'MAGN', 'PRES', 'GNSS', 'WIFI')
DEFINITIONS = {
    'scope': 'Four previously scored recordings, two paired routes. Counts are correlated.',
    'groups': 'Time since a usable Wi-Fi observation at the last display, including any '
              'fractional time to the marker. Seconds <=5, (5,15], >15. Never seen counts as old.',
    'receipt': 'Age since latest app receipt through each 2 Hz tick. For markers add time '
               'from the latest display. GPS40 and GPS15 require positive reported accuracy '
               'at most 40 or 15 m. A receipt is not evidence of a correct position.',
    'raw_wifi': 'WIFI counts include all raw callbacks before age, strength or survey matching. '
                'captured counts use signals.capture. Grouping uses outage.cache matched events.',
    'motion': 'Tick speed is twice the calibrated IMU step length. Marker speed averages the '
              'preceding 6 s. Moving means >0.25 m/s. Turn means absolute net 6 s yaw >60 deg.',
    'mag_ready': 'Gravity and magnetic sample checks of signal_match.features.magnetic passed.',
    'chord': 'Straight-line distance between consecutive measured horizontal positions.',
    'coverage': 'Nearest same-floor survey checkpoint or radio.positions training scan, within '
                '5 m. Scan locations may be interpolated between training markers.',
    'map': 'Outside raster means beyond the calibrated floor image. This does not identify '
           'outdoor locations inside the image. Ground is level 0.',
    'outcome': 'Original fused display on the correct floor within 5 m. Subgroups overlap.',
}


def version():
    names = ('field16/availability.py', 'outage/cache.py', 'uah_trial/result.json',
             'uah_trial/score.py', 'uah_trial/release.py', 'uah_trial/survey.py',
             'uah_trial/sensitivity.py', 'uah_trial/sensitivity.json', 'uah_trial/convert.py',
             'uah_trial/signals.py', 'uah_trial/radio.py', 'uah_trial/plan.py',
             'tracking/train.py', 'tracking/filter.py', 'tracking/motion.py',
             'route_transfer/site17.py', 'signal_match/features.py', 'signal_match/extract.py',
             'slot_signal/extract.py', 'history_rank/ipin16_source.py')
    return {key: sv.train.digest(HERE.parent/key) for key in names}


def age(t, stamps):
    if not len(stamps):
        return np.full(len(t), np.inf)
    stamps = np.sort(stamps)
    k = np.searchsorted(stamps, t, side='right')-1
    return np.where(k >= 0, t-stamps[k], np.inf)


def sensors(archive, i, a, imu, events):
    t = a['t']
    raw = cache.sensor(archive, i)
    channels = {}
    for name in SENSORS:
        pattern = rb'^'+name.encode('ascii')+rb';([^;]+)'
        stamps = np.fromiter((float(m[1]) for m in re.finditer(pattern, raw, re.M)), float)
        channels[name] = age(t, stamps)
    for limit in (15, 40):
        accuracy = a['gps'][:, 2]
        channels['GPS'+str(limit)] = age(t, t[(accuracy > 0.) & (accuracy <= limit)])
    packets = signals.capture(raw, t)
    channels['captured'] = age(t, t[np.unique(packets['tick'])])
    acc = sv.port.release.parse(b'\n'.join(re.findall(rb'^ACCE;[^\r\n]+', raw, re.M)))['ACCE']
    mag = sv.site17.extra(b'\n'.join(re.findall(rb'^MAGN;[^\r\n]+', raw, re.M)), '2018')['MAGN']
    _, ready = sv.site17.magnetic(t, acc, mag)
    return dict(age=sensitivity.age(t, events), speed=2.*abs(imu['v']),
                ready=ready, **channels)


def coordinates(y, origin):
    pos = xy(y, origin)
    return pos[:, 0]+1j*pos[:, 1]


def outside(diagram, point, level):
    result = np.zeros(len(level), bool)
    for floor, layer in diagram.layers.items():
        use = level == floor
        h, w = layer.raster.shape
        loc = (point[use]-layer.centre)*layer.factor
        x = np.rint((w-1)/2+loc.real)
        y = np.rint((h-1)/2-loc.imag)
        result[use] = (x < 0) | (x >= w) | (y < 0) | (y >= h)
    return result


def markers(a, imu, frames, y, view, training, diagram):
    origin, t = a['origin'], a['t']
    q = y[1:, 0]
    k = np.searchsorted(t, q, side='right')-1
    if (k < 0).any() or (q-t[k] > .501).any() or not np.isfinite(view[k]).all():
        raise ValueError('Missing or stale scored display')
    result = {key: frames[key][k]+q-t[k] for key in (*SENSORS, 'GPS15', 'GPS40', 'captured', 'age')}
    first = np.maximum(-1, k-12)
    def total(values):
        cum = np.r_[0., np.cumsum(values)]
        return cum[k+1]-cum[first+1]
    speed = total(frames['speed'])/(k-first)
    turn = abs(total(imu['turn'])) > np.pi/3.
    all_points = coordinates(y, origin)
    end, level = all_points[1:], y[1:, 3]
    def nearest(z, floor):
        return np.where(level[:, None] == floor, abs(z-end[:, None]), np.inf).min(axis=1)
    refs = np.concatenate([r['mark'] for r in training])
    keys = np.unique(np.concatenate([r['token'] for r in training]))
    atlas = [radio.positions(r, keys, origin) for r in training]
    scan = nearest(np.concatenate([r[1] for r in atlas]), np.concatenate([r[2] for r in atlas]))
    physical = nearest(coordinates(refs, origin), refs[:, 3])
    distance = abs(view[k, 0]+1j*view[k, 1]-end)
    same = view[k, 2] == level
    return dict(result, speed=speed, ready=frames['ready'][k], turn=turn, level=level,
                scan=scan, physical=physical, beyond=outside(diagram, end, level),
                chord=abs(np.diff(all_points)), passed=(distance <= 5.) & same,
                correct_floor=same, change=np.diff(y[:, 3]) != 0,
                previous_outside=np.r_[False, distance[:-1] > 5.])


def summarize(rows, handsets, endpoints=False):
    data = {key: np.concatenate([row[key] for row in rows]) for key in rows[0]}
    phone = np.concatenate([np.full(len(row['age']), device)
                            for row, device in zip(rows, handsets, strict=True)])
    elapsed = data['age']
    groups = dict(recent_5=elapsed <= 5., age_5_15=(elapsed > 5.) & (elapsed <= 15.),
                  older_15=elapsed > 15.)
    result = {}
    for label, m in groups.items():
        def count(mask):
            return int((mask & m).sum())
        def median(key):
            return round(float(np.median(data[key][m])), 3) if m.any() else None
        gaps = {key: dict(over_half=count(data[key] > .501), over_5=count(data[key] > 5.),
                          over_15=count(data[key] > 15.))
                for key in (*SENSORS, 'GPS15', 'GPS40', 'captured')}
        row = dict(n=int(m.sum()), handset_types=len(np.unique(phone[m])), gaps=gaps,
                   median_speed_mps=median('speed'), moving=count(data['speed'] > .25),
                   mag_ready=count(data['ready']))
        if endpoints:
            masks = dict(ground=data['level'] == 0, upper=data['level'] > 0,
                         near_scan=data['scan'] <= 5., near_marker=data['physical'] <= 5.,
                         moving=data['speed'] > .25, gps40_5=data['GPS40'] <= 5.,
                         gps15_5=data['GPS15'] <= 5.)
            masks.update({key: data[key] for key in ('turn', 'previous_outside', 'beyond', 'change')})
            row.update(pass5=count(data['passed']), floor=count(data['correct_floor']),
                       median_chord_m=median('chord'), median_nearest_scan_m=median('scan'),
                       median_nearest_marker_m=median('physical'),
                       subgroups={k: dict(n=count(use), pass5=count(use & data['passed']))
                                  for k, use in masks.items()})
        result[label] = row
    return result


def main():
    source = version()
    if set(cache.REG) != {3, 5, 7, 8} or set(release.ASSIGNMENT) != set(cache.REG):
        raise ValueError('Only previously scored UAH recordings')
    items, token, stamp = score.forecasts()
    frozen = sv.train.jsonfile(sv.HERE/'result.json')
    reference = sv.train.jsonfile(sv.HERE/'sensitivity.json')
    if (set(items) != set(cache.REG) or token != frozen['seal'] or stamp != frozen['commitment']
            or sv.train.jsonfile(cache.LOCAL/'cache.json')['stamp'] != stamp):
        raise ValueError('Trial or commitment mismatch')
    training = [signals.load(pair) for pair in sv.ALL]
    ticks, points, handsets = [], [], []
    with sv.data() as archive:
        for i, (t, start, origin, views) in items.items():
            a, imu, events = cache.load(i)
            for name, value in (('t', t), ('start', start), ('origin', origin)):
                np.testing.assert_array_equal(a[name], value)
            readings = sensors(archive, i, a, imu, events)
            ticks.append(readings)
            _, device, n = release.ASSIGNMENT[i]
            handsets.append(device)
            with archive.open(release.names(i)[1]) as f:
                y = np.array([release.parse(line, origin) for line in f if line.strip()])
            if len(y) != n or not np.array_equal(y[0], start):
                raise ValueError('Unexpected launch or marker count')
            diagram = plan.build(archive, origin)
            points.append(markers(a, imu, readings, y, views['fused'], training, diagram))
    endpoints = summarize(points, handsets, True)
    for name, row in endpoints.items():
        ref = reference['groups'][name]
        if (row['n'], row['pass5']) != (ref['n'], ref['full']):
            raise ValueError('Failed to reproduce published sensitivity counts')
    if version() != source:
        raise ValueError('Availability sources changed')
    report = dict(source=source, definitions=DEFINITIONS, ticks=summarize(ticks, handsets),
                  markers=endpoints)
    sv.train.dump(HERE/'availability.json', report)


if __name__ == '__main__':
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1):
        main()
