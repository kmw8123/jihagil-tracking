"""Read only the app's static map. Save counts, source checksums and errors, never fixes."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from stationmap import load_station
from stationmap.check import native_check
from stationmap.projection import controls
from tracking.train import xy
from . import StationStream

HERE = Path(__file__).resolve().parent
SOURCE = ('__init__.py', 'adapter.py', 'check.py', '../stationmap/adapter.py',
          '../stationmap/projection.py', '../stationmap/check.py', '../tracking/train.py')
APP_CODE = ('src/domain/georeference.ts', 'src/domain/stationGeo.ts', 'src/domain/stationGeo.test.ts')
MAP = ('public/position-lab-map.json', 'public/models/gangnam-facility-access.json',
       'src/data/stationSlopeStairs.json', 'public/models/gangnam-isometric-catalog.json')


def hashes(root, names):
    return {key: sha256((root/key).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
            for key in names}


def source(root):
    return dict(adapter=hashes(HERE, SOURCE), app=hashes(root, APP_CODE + MAP))


def require(condition, text):
    if not condition:
        raise ValueError(text)


def error(left, right, tolerance=1.e-5):
    require(left.shape == right.shape, 'Shape changed')
    maximum = float(np.linalg.norm(left-right, axis=-1).max(initial=0.))
    require(maximum < tolerance, 'Coordinate mismatch')
    return maximum


def samples(root):
    def read(key):
        return json.loads((root/MAP[key]).read_text(encoding='utf-8-sig'))

    m = read(0)
    groups = {floor: defaultdict(list) for floor in m['floor_heights']}
    for item in m['nodes']:
        groups[item['level']]['nodes'].append(item['position'])
    for edge in m['walk_segments']:
        groups[edge['floor']]['walk_vertices'].extend(edge['path_xyz'])
    middle = []
    for data in (m, read(1), read(2)):
        for link in data['connectors']:
            path = link['path_xyz']
            groups[link['from_floor']]['connector_ends'].append(path[0])
            groups[link['to_floor']]['connector_ends'].append(path[-1])
            # Even an exact 3D path does not tell us the model's floor during a ride.
            middle.extend(path[1:-1])
    for gate in read(3)['gatePassages']:
        groups[gate['floor']]['gate_ends'].extend([gate['a'], gate['b']])
    return groups, np.asarray(middle, float)[:, [0, 2]]


def inspect(root, compare_app=False):
    before = source(root)
    station = load_station(root, 'gangnam')
    proj = station.projection
    stream = StationStream(station)
    groups, middle = samples(root)
    pairs, floor_stats = [], {}
    level_points = defaultdict(set)
    count = 0
    for name, by_kind in groups.items():
        points = np.asarray([p for block in by_kind.values() for p in block], float)
        xz = points[:, [0, 2]]
        pairs.append(xz)
        level = 0 if name == 'G' else -int(name[1:])
        for p in xz:
            level_points[tuple(p)].add(name)
        # The supplied levels are the source's registered levels. Never compute one from Y.
        ll = proj.wgs84(xz)
        refs = np.column_stack((np.zeros(len(xz)), ll))
        en = xy(refs, station.geo['origin'])
        converted = np.empty_like(xz)
        for j, (east, north) in enumerate(en):
            # Independent coordinate probes on a synthetic clock, not a walk.
            frame = stream.tick(.5*count, [east, north, level])
            require(frame['valid'] and frame['floor'] == name, 'Incorrect level or invalid position')
            converted[j] = frame['x'], frame['z']
            count += 1
        floor_stats[name] = dict(counts={k: len(v) for k, v in by_kind.items()}, total=len(xz),
                                 converted=len(converted), distinct_xz=len(np.unique(xz, axis=0)),
                                 max_xz_error_m=error(converted, xz),
                                 max_en_error_m=error(stream.model_xy(converted), en))
    all_xz = np.vstack([*pairs, middle])
    support = station.geo['xyz'][:, :2]
    fixture = controls(root/'src/domain', 'gangnam')
    fixture_en = xy(np.column_stack((np.zeros(len(fixture)), fixture[:, :2])),
                    station.geo['origin'])
    result = dict(station='gangnam', source=before, explicit_floor_samples=count, floors=floor_stats,
                  distinct_xz_multiple_levels=sum(len(levels) > 1 for levels in level_points.values()),
                  connector_interiors_xz_only=len(middle), support_xz_only=len(support),
                  max_interior_xz_error_m=error(stream.original_xz(stream.model_xy(middle)), middle),
                  max_support_en_error_m=error(stream.model_xy(stream.original_xz(support)), support),
                  fixture_count=len(fixture),
                  max_fixture_error_m=error(stream.original_xz(fixture_en), fixture[:, 2:], .008))
    if compare_app:
        # Existing opt-in Node check, using only a trusted local app checkout.
        refs = np.column_stack((np.zeros(len(all_xz)), proj.wgs84(all_xz)))
        diff = float(native_check(root, 'gangnam', all_xz, refs))
        require(diff < 1.e-5, 'App conversion changed')
        result['native'] = dict(samples=len(all_xz), max_xz_error_m=diff)
    require(before == source(root), 'Inputs changed while checking the map')
    return result


def main():
    if not __debug__:
        raise SystemExit('Assertions must be enabled')
    parser = argparse.ArgumentParser()
    parser.add_argument('app_root', type=Path)
    parser.add_argument('--compare-app', action='store_true', help='Run trusted app stationGeo.ts')
    parser.add_argument('--record', action='store_true', help='Create a new aggregate report')
    args = parser.parse_args()
    result = inspect(args.app_root, args.compare_app)
    if args.record:
        with (HERE/'report.json').open('x', encoding='utf8', newline='\n') as f:
            json.dump(result, f, allow_nan=False, indent=2)
            f.write('\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'source'}, allow_nan=False, indent=2))


if __name__ == '__main__':
    main()
