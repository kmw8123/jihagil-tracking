"""AS4-only post-hoc pressure consistency with frozen geometry and causal priors."""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

from ..velocity import grade
from . import compare as c
import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / 'summary.json'
base, require = grade.base, grade.require


def stamp():
    return {name: base.digest(HERE / name) for name in
            ('PLAN.md', 'compare.py', 'study.py', '../velocity/grade.json')}


def boundary_table(xyz):
    parts = base.groups(xyz)
    require(Counter((k, j-i) for i, j, k in parts) ==
            {('up', 3): 24, ('down', 3): 24, ('landing', 1): 38}, 'Unexpected survey')
    registry, visits = {}, []
    for i, j, kind in parts:
        if kind == 'landing':
            continue
        key = grade.edge(xyz, (i, j, kind))
        height = float(abs(xyz[j, 2]-xyz[i, 2]))
        if key not in registry:
            registry[key] = (len(registry), height)
        edge, fixed = registry[key]
        require(fixed == height, 'Inconsistent boundary')
        visits.append(c.Visit(i, j, edge, 1 if kind == 'up' else -1, fixed))
    multiplicity = Counter(v.key for v in visits)
    count = {str(k): v for k, v in sorted(Counter(multiplicity.values()).items())}
    require(len(multiplicity) == 8, 'Unexpected number of distinct flights')
    shared = sum(a.end == b.start and a.key == b.key for a,b in zip(visits, visits[1:]))
    return visits, dict(distinct=len(registry), traversals=len(visits),
                        edges_by_visits=count, shared_reversals=shared,
                        paired_visits=sum(a.key == b.key for a,b in combinations(visits,2)))


def devices(z, xyz, prior):
    signals = {}
    for (task, model), entry in sorted(base.index(z).items()):
        if task != 'AS4':
            continue
        member = entry.filename.replace('_Sensors_', '_Dots_')
        with z.open(member) as f:
            marks = np.array(list(base.dot_reader(f)), np.int64)
        require(np.array_equal(marks[:, 0], np.arange(len(xyz))), 'Unexpected marks')
        ms = marks[:, 1] - marks[0, 1]
        require(np.all(np.diff(ms) > 0), 'Non-increasing marks')
        time, pressure = grade.pressure(z.read(entry), marks[0, 1])
        bins = grade.medians(time, pressure, ms[-1])
        coverage = dict(bins=len(bins), available=int(sum(np.isfinite(bins))))
        require(coverage == prior['coverage'][model], 'Different pressure coverage')
        signals[model] = (ms, bins)
    require(len(signals) == 4, 'Different device set')
    return signals


def measure(signals, visit, phone, dt):
    ms, bins = signals[phone]
    start = ms[visit.start]
    end = ms[visit.end] + dt
    require(start < end - 1000, 'Endpoint window overlaps start')
    q = np.array([start, end-1000, end-500, end], np.int64)
    p0, *tail = grade.lookup(bins, q, ms[-1])
    return c.height(visit.sign, p0, tail)


def evaluate():
    source = stamp()
    prior = json.loads(grade.OUTPUT.read_text('utf8'))
    require(prior['source_sha256_lf'] == grade.stamp() and
            prior['archive_sha256'] == base.reference.SPEC[1], 'Previous source changed')
    with base.reference.archive(offline=True) as z:
        xyz = grade.read_survey(z)
        visits, geometry = boundary_table(xyz)
        signals = devices(z, xyz, prior)
    rows = c.replay(visits, list(signals), lambda v,p,t: measure(signals,v,p,t))
    previous = prior['groups']['all']['later']['0']
    later = [r for r in rows if r.visit != visits[0]]
    check = c.score(later, grade.errors)
    require([check[k] for k in ('total','observed','missing')] ==
            [previous[k] for k in ('total','observed','missing')] and
            check['survey']['abs_m'] == previous['height_abs_m'], 'Nominal mismatch')
    results = c.evaluate(rows, signals, grade.errors)
    require(source == stamp() and prior['source_sha256_lf'] == grade.stamp(), 'Source changed')
    return dict(source_sha256_lf=source, archive_sha256=prior['archive_sha256'],
                walks=1, development_reused=True, independent_test=False, field_verified=False,
                model_evaluation=False, stop_truth=False, known_edge_direction=True,
                nominal_reproduced=True, geometry=geometry, **results)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--save', action='store_true')
    args = cli.parse_args()
    result = evaluate()
    require(not OUTPUT.is_symlink(), 'Unexpected path')
    if args.save and not OUTPUT.exists():
        with OUTPUT.open('x', encoding='utf8', newline='\n') as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write('\n')
    else:
        require(result == json.loads(OUTPUT.read_text('utf8')), 'Different aggregates')
    print('Verified AS4 history and endpoint sensitivity. Supports primary:',
          result['supports_primary'])
