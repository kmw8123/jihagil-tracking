"""Aggregate a frozen display at actual post-launch survey marks only."""
import json
import hashlib
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from reception_path import floors, SITES, check, read
from . import context as ctx

HERE = Path(__file__).resolve().parent
OUTPUT = HERE/'aggregate.json'


def version():
    src = ('PLAN.md __init__.py audit.py context.py ../reception_path/floors.py '
           '../reception_path/floors.json ../reception_path/replay.py ../reception_path/score.py '
           '../segment_motion/prepare.py ../segment_motion/streams.json '
           '../route_transfer/evaluate.py ../pressure_pair/evaluate.py '
           '../recorder_channels/evaluate.py ../tracking/evaluate.py ../tracking/train.py')
    return {k: hashlib.sha256((HERE/k).read_bytes()).hexdigest() for k in src.split()}


def validate(doc, ref):
    groups = doc['groups']
    check(set(groups) == set(ref) == {'all', 'single', 'multi', *SITES}, 'Coverage')
    for key, row in groups.items():
        old = ref[key]['scores']['research']
        check(old['miss'] == 0 and (row['walks'], row['routes'], row['n'], row['p3'], row['hit'],
              row['xy'], row['level']) == (ref[key]['walks'], ref[key]['routes'], old['n'],
              old['p3'], old['p5'], old['xy'], old['n']-old['floor']), 'Different frozen outcome')
    check(groups['all']['hit'] == 658 and groups['multi']['xy'] == 22
          and doc['phases']['changed']['n'] == 98, 'Unexpected model or split')
    for subset in (doc['by_site'], doc['phases']):
        for key in ('n', 'p3', 'hit', 'xy', 'level'):
            check(sum(row[key] for row in subset.values()) == groups['multi'][key], 'Phase totals')
    for key in ('previous', 'following', 'range_m', 'next_hit', 'lag'):
        for tag, n in doc['sequence'][key].items():
            check(sum(row[key][tag] for row in doc['phases'].values()) == n, 'Context mismatch')
    for row in (doc['sequence'], *doc['phases'].values()):
        n = row.get('xy', groups['multi']['xy'])
        check(all(sum(row[key].values()) == n for key in ('previous', 'following', 'range_m', 'next_hit'))
              and sum(row['lag'].values())+row['next_hit']['not_observed'] == n
              and row['next_hit']['one'] == row['following']['hit'], 'Recovery counts')
        for prev, count in row['previous'].items():
            check(sum(row['cross'][prev].values()) == count, 'Previous outcomes')
        for nxt, count in row['following'].items():
            check(sum(x[nxt] for x in row['cross'].values()) == count, 'Subsequent outcomes')
    runs = doc['episodes']
    check(runs['xy'] == 22 and sum(runs['lengths'].values()) == runs['n'], 'Episode counts')
    for row in doc['concentration'].values():
        check(row['errors'] == 22 and row['top1'] <= row['top3'] <= 22 and
              row['repeated_errors'] <= row['comparable_errors'] <= 22, 'Repeat counts')
    d = doc['direction']
    check(d['errors'] == 22 and d['any_repeated'] ==
          d['same_repeated']+d['opposite_repeated']-d['both_repeated'] and
          d['any_repeated']+d['no_peer']+d['ambiguous'] <= 22 and
          d['same_comparable']+d['opposite_comparable']-d['both_comparable']
          +d['no_peer']+d['ambiguous'] == 22, 'Orientation counts')


def main():
    source = version()
    old = read('floors')
    check(old['source'] == floors.version(), 'Frozen baseline changed')
    files = floors.prev.ready()
    index = floors.sc.r.ready()
    walks = []
    for site in SITES:
        for i in range(floors.sc.r.infer.rec.N[site]):
            prior = floors.prev.load(site, i, files)
            clock = floors.sc.r.load(site, i, index)
            check(np.allclose(prior['t'], clock['t'], atol=1.e-6, rtol=0.) and
                  np.allclose(prior['origin'], clock['origin'], atol=1.e-8, rtol=0.), 'Clock mismatch')
            # Exactly the same precomputed ranked display, time axis and origin as floors.py.
            display = prior['ranked']
            y = floors.sc.e.ev.truth(site, i)
            score = floors.sc.e.markers(clock['t'], display, y, clock['origin'])
            marks = floors.sc.e.ev.points(y)
            walks.append(ctx.walk(site, i, marks, y[:, 0], score))
    doc = dict(source=source, **ctx.diagnose(walks))
    validate(doc, old['groups'])
    check(source == version() and files == floors.prev.ready() and index == floors.sc.r.ready()
          and old['source'] == floors.version(), 'Changed sources')
    if OUTPUT.exists():
        check(doc == json.loads(OUTPUT.read_text('utf8')), 'Inconsistent prior result')
    else:
        with OUTPUT.open('x', encoding='utf8', newline='\n') as f:
            json.dump(doc, f, indent=2, allow_nan=False)
            f.write('\n')
    print(doc['groups']['multi'], doc['sequence'], doc['episodes'], doc['direction'])
    print({k: (r['n'], r['xy'], r['level']) for k, r in doc['phases'].items()})
    print(doc['concentration'])


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
