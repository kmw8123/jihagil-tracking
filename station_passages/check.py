"""Local map self-check. Persist counts and content hashes only."""
import argparse
from collections import Counter, defaultdict
import json
from math import isinf
from pathlib import Path

from station_stream.check import APP_CODE, MAP, hashes
from .assets import read_lines
from .graph import PassageMap

HERE = Path(__file__).resolve().parent
NAMES = ('gangnam', 'ddp', 'wangsimni')


def source(root):
    return dict(python=hashes(HERE, ('__init__.py', 'graph.py', 'assets.py', 'check.py', 'pc.mjs',
                                     '../stationmap/adapter.py', '../stationmap/projection.py',
                                     '../station_stream/check.py')),
                app=hashes(root, APP_CODE+MAP+('src/data/ddp.json', 'src/data/wangsimni.json')))


def require(value):
    if not value:
        raise ValueError('Map consistency check failed')


def inspect(root, name):
    lines, count, pc = read_lines(root, name)
    graph = PassageMap(lines)
    closed = PassageMap(row for row in lines if row.kind != 'gate')
    counts = defaultdict(Counter)
    incident = defaultdict(set)
    for edge in lines:
        incident[edge.a].add(edge.kind)
        incident[edge.b].add(edge.kind)
        for mid in edge.via_ids:
            incident[mid].add(edge.kind)
    support = {i for i, kinds in incident.items() if 'walk' in kinds}
    for edge in lines:
        if edge.kind == 'join' and edge.b in support:
            support.add(edge.a)
    for edge in lines:
        result = counts[edge.kind]
        result['lines'] += 1
        if edge.kind == 'join':
            continue
        if edge.kind != 'walk':
            result['ends_on_walk'] += sum(i in support for i in (edge.a, edge.b))
            result['both_on_walk'] += int(edge.a in support and edge.b in support)
            left = graph._nodes[edge.a]
            right = graph._nodes[edge.b]
            require(any(j == right and d == edge.length for j, d, *_ in graph._adj[left]))
        a = (*edge.points[0][:2], edge.start)
        b = (*edge.points[-1][:2], edge.end)
        if edge.kind == 'gate':
            # QA only: distinguish input ambiguity from an illicit graph bypass.
            # No node numbers are received by graph.check or returned to the model.
            if pc is not None:
                def anchor(k):
                    j = closed._nodes[k]
                    return {(j, j): (0., 0.)}
                for start, end in ((edge.a, edge.b), (edge.b, edge.a)):
                    require(isinf(closed._shortest(anchor(start), anchor(end), False)[0]))
                    result['no_bypass_including_other_levels'] += 1
            for x, y in [(a, b), (b, a)]:
                blocked = closed.check(x, y, 1.e6)
                require(blocked.possible is None)
                result['gate_removed_'+blocked.reason] += 1
        # Allow at most one recorded rounding link (<= 5.1 cm) at each endpoint.
        out = graph.check(a, b, edge.length+.102)
        result[out.reason] += 1
        if out.possible:
            require(out.transitions >= int(edge.start != edge.end))
            require(out.distance_m <= edge.length+.102+1.e-8)
            if edge.kind == 'gate':
                require(out.gates >= 1)
            if out.distance_m > 1.e-5:
                short = graph.check(a, b, out.distance_m-1.e-5)
                require(short.possible is False)
                result['shorter_budget_blocked'] += 1
        else:
            require(out.reason == 'ambiguous')
    # Check points on each level against every other level at identical EN with no budget.
    other = Counter()
    for (x, y, _), level in graph._positions:
        for target in graph._levels-{level}:
            result = graph.check((x, y, level), (x, y, target), 0.)
            require(result.possible is not True)
            other[result.reason] += 1
    report = dict(nodes=count, levels=len(graph._levels), groups=dict(counts),
                  wrong_level_zero_budget=dict(other))
    if pc is not None:
        report['pc'] = pc
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('app_root', type=Path)
    parser.add_argument('--record', action='store_true')
    parser.add_argument('--recheck', action='store_true')
    args = parser.parse_args()
    require(not (args.record and args.recheck))
    src = source(args.app_root)
    result = {name: inspect(args.app_root, name) for name in NAMES}
    require(source(args.app_root) == src)
    if args.record or args.recheck:
        target = HERE/'report.json'
        if args.recheck:
            # Allow refreshing aggregate checks only on the same pinned app assets.
            old = json.loads(target.read_text(encoding='utf8'))
            require(old['source']['app']==src['app'] and old['sites']['gangnam']['pc']==result['gangnam']['pc'])
        out = HERE/'report.next.json' if args.recheck else target
        with out.open('x', encoding='utf8', newline='\n') as f:
            json.dump(dict(source=src, sites=result), f, indent=2)
            f.write('\n')
        if args.recheck:
            out.replace(target)
    print(json.dumps({k: {v: row for v, row in item.items() if v!='pc'} for k,item in result.items()}))


if __name__ == '__main__':
    main()
