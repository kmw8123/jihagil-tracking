"""Trusted local app assets. Use the stationmap placement and original edge topology."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from stationmap import adapter as m
from station_stream.check import MAP
from .graph import Passage

HERE = Path(__file__).resolve().parent


def _validate(root, files):
    for path, digest in files.items():
        name = (root/path).resolve()
        if not name.is_relative_to(root) or sha256(name.read_bytes()).hexdigest() != digest:
            raise ValueError('PC source or audit mismatch')


def _runtime(root):
    root = root.resolve()
    report = HERE/'report.json'
    expected = None
    if report.is_file():
        entry = json.loads(report.read_text(encoding='utf8'))['sites']['gangnam']['pc']
        expected = entry['files']
        _validate(root, expected)
    env = os.environ.copy()
    env.pop('NODE_OPTIONS', None)
    env['NODE_DISABLE_COMPILE_CACHE'] = '1'
    proc = subprocess.run(['node', str(HERE/'pc.mjs'), '--pipe'], cwd=root,
                          input=b'passages-v1', capture_output=True, timeout=240, env=env)
    if proc.returncode:
        raise ValueError('Gangnam requires a trusted PC checkout, matching QA, and Node 24')
    data = json.loads(proc.stdout)
    if expected is not None and expected != data['files']:
        raise ValueError('Different set of PC source files')
    _validate(root, data['files'])
    return data


def _gangnam(root, proj):
    _, nodes, paths = m._gangnam(root, proj)  # CRS, source, catalogue and model hashes
    base, facilities, stairs = (m._read(root/file) for file in MAP[:3])
    pc = _runtime(root)
    lines = []
    vertices = set()
    def walk_key(level, p):
        return ('vertex', level, tuple(p))

    for item, keep in zip(base['walk_segments'], pc['allowedWalk'], strict=True):
        if not keep:
            continue
        level = m._floor(item['floor'])
        p = item['path_xyz']
        ids = tuple(walk_key(level, q) for q in p)
        vertices.update(ids)
        lines.append(Passage(ids[0], ids[-1], level, level, p, via_ids=ids[1:-1]))
    declared = {k: (m._floor(f), p) for k, p, f in nodes}
    indexed = {}
    def register(level, point, key):
        indexed.setdefault((level, tuple(point)), set()).add(key)
    for k, (level, p) in declared.items():
        register(level, p, k)
    flags = iter(pc['allowedFacility'])
    for source in (base, facilities, stairs):
        for item in source['connectors']:
            if not next(flags):
                continue
            p = item['path_xyz']
            ids, levels = [], []
            for flag, q in [('from', p[0]), ('to', p[-1])]:
                level = m._floor(item[flag+'_floor'])
                # Only an original, named terminal or the exact same facility endpoint.
                if source is base:
                    key = item[flag+'_node']
                    if declared[key] != (level, q):
                        raise ValueError('Connector differs from registered landing')
                else:
                    key = ('facility', item['physical_connector_id'], level, tuple(q))
                ids.append(key)
                register(level, q, key)
                levels.append(level)
            lines.append(Passage(*ids, *levels, p, item['movement'], False))
    if list(flags) or len(nodes) != len(declared):
        raise ValueError('Inconsistent station assets')

    # Only post-replacement lanes with a successful PC crossing in this direction.
    mouths = {}
    directed = set()
    for f, a, b in pc['gates']:
        level = m._floor(f)
        for p in (a, b):
            mouths[level, tuple(p)] = ('mouth', level, tuple(p))
        directed.add((level, tuple(a), tuple(b)))
    for level, a, b in sorted(directed):
        both = (level, b, a) in directed
        if both and a > b:
            continue
        lines.append(Passage(mouths[level, a], mouths[level, b], level, level, [a, b], 'gate', both))
    accepted = set()
    for f, p, outbound in pc['approaches']:
        level = m._floor(f)
        targets = indexed.get((level, tuple(p[-1 if outbound else 0])), set())
        if len(targets) != 1:
            continue
        landing, = targets
        mouth = mouths[level, tuple(p[0 if outbound else -1])]
        a, b = (mouth, landing) if outbound else (landing, mouth)
        lines.append(Passage(a, b, level, level, p, 'walk', False))
        accepted.add((mouth, outbound))
    pc['stats']['unambiguous_approaches'] = len(accepted)
    pc['stats']['fully_attached_lanes'] = sum(
        all((mouths[level, x], way) in accepted for x in (a, b) for way in (True, False))
        for level, a, b in directed if a < b and (level, b, a) in directed)
    # Gangnam positions and route exports differ slightly in precision and map Y.
    # Require reciprocal uniqueness, never nearest, and charge the full 3D join.
    links = {}
    for key, (level, (x, y, z)) in declared.items():
        links[key] = [v for v in vertices if v[1] == level and abs(v[2][1]-y) <= .05
                      and (v[2][0]-x)**2+(v[2][2]-z)**2 <= .001**2]
    incidence = Counter(v for candidates in links.values() for v in candidates)
    for key, candidates in links.items():
        if len(candidates) == 1 and incidence[candidates[0]] == 1:
            target = candidates[0]
            level, p = declared[key]
            if tuple(p) == target[2]:
                raise ValueError('Unexpected exact alias, recheck placement')
            lines.append(Passage(key, target, level, level, [p, target[2]], 'join'))
    return nodes, lines, dict(stats=pc['stats'], files=pc['files'])


def _interchange(root, name):
    _, nodes, paths = m._interchange(root, name)  # source via, gate and grade checks
    graph = m._read(root/'src/data'/(name+'.json'))
    levels = {k: m._floor(f) for k, _, f in nodes}
    lines = []
    for edge, p in zip(graph['edges'], paths, strict=True):
        a, b = edge['a'], edge['b']
        kind = 'grade' if edge.get('outdoorGrade') else edge['kind']
        lines.append(Passage(a, b, levels[a], levels[b], p, kind))
    return nodes, lines, None


def read_lines(root, name):
    if name not in ('gangnam', 'ddp', 'wangsimni'):
        raise ValueError('Unsupported app station')
    root = Path(root)
    proj = m.read_projection(root, name)
    nodes, raw, pc = _gangnam(root, proj) if name == 'gangnam' else _interchange(root, name)
    if len(nodes) != len({n[0] for n in nodes}):
        raise ValueError('Repeated name in map')
    xyz = np.vstack([v.points for v in raw])
    local = m._to_local(proj, proj.wgs84([0., 0.]), xyz)
    i, lines = 0, []
    for row in raw:
        p = local[i:i+len(row.points)].tolist()
        lines.append(Passage(row.a, row.b, row.start, row.end, p, row.kind, row.both, row.via_ids))
        i += len(row.points)
    return lines, len(nodes), pc
