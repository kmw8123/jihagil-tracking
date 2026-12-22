"""Offline checks for the four public endpoint-direction artifacts.

Run python -B -O -S -m perfloc_track.check_arrival. No inference, private
measurements or numerical packages are needed. The private training sample
fingerprint is checked against its recorded value, not regenerated.
"""
import hashlib
import math

from . import verify as prior
from .verify import check, counts, equal, keys, paired, read, summed

YEARS = ('2019', '2020', '2022', '2025')
METHODS = ('base', 'learned', 'hybrid', 'rule', 'fallback')
FIELDS = 'n correct missing changes detected unavailable_changes gain loss'.split()
GROUPS = dict(ipin=YEARS, stairs=('AS4',), lift=('AS5',), level=('AS1', 'AS2', 'AS3', 'AS6'))
TREES = 'perfloc_track/direction_trees.json'
BINARY = 'floor_integral/weights.npz'
SAMPLES = '4b2230978d806cfab3f40d197f0e9afa6bd773dcc43f2616e5a3b960f4fef08f'
TRAIN = set("""perfloc_track/ARRIVAL.md perfloc_track/arrival.py perfloc_track/learn.py
    floorflow/train.py floorflow/model.py""".split())
END = TRAIN | prior.HEIGHT | {TREES, BINARY, 'perfloc_track/endpoints.py', 'perfloc_track/evidence.py',
                               'perfloc_track/training.json', 'perfloc_track/imu.py', 'floor_integral/model.py'}
COHERENCE = END | prior.SOURCES['transfer'] | {'perfloc_track/coherence.py'}


def digest(name):
    if name == 'archive':
        return prior.ARCHIVE
    if name == BINARY:
        path = prior.ROOT / BINARY
        check(path.resolve() == path, 'Redirected IMU weights')
        data = path.read_bytes()
    else:
        data = prior.content(name)
    return hashlib.sha256(data).hexdigest()


def report(name, fields, sources):
    obj = read(f'perfloc_track/{name}.json')
    keys(obj, ['source', *fields])
    keys(obj['source'], sources)
    for src in sources:
        check(obj['source'][src] == digest(src), f'{name} stale dependency {src}')
    return obj


def finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def tree(nodes, width):
    check(type(nodes) is list and 1 <= len(nodes) <= 13, 'Invalid tree size')
    pending, seen = [0], set()
    while pending:
        i = pending.pop()
        check(i not in seen and 0 <= i < len(nodes), 'Invalid tree link')
        seen.add(i)
        f, threshold, left, right, value = nodes[i]
        check(all(type(x) is int for x in (f, left, right)) and finite(threshold)
              and finite(value), 'Invalid tree node')
        if f == -1:
            check(left == right == 0 and threshold == 0, 'Invalid leaf')
        else:
            check(0 <= f < width and left > i and right > i, 'Invalid decision')
            pending.extend((left, right))
    check(len(seen) == len(nodes), 'Unreachable node')


def training():
    r = report('training', ('counts', 'features', 'samples', 'weights', 'numpy', 'sklearn'), TRAIN)
    check(r['samples'] == SAMPLES and r['weights'] == digest(TREES), 'Training fingerprints')
    check(r['features'] == 49 and r['numpy'] == '2.5.1' and r['sklearn'] == '1.8.0',
          'Training configuration')
    cases = r['counts']
    keys(cases, YEARS)
    fields = 'walks with_pressure marks used down flat up'.split()
    controls = read('floor_integral/train.json')['source']
    for year, row in cases.items():
        keys(row, fields)
        counts(row, fields)
        old = controls[year]
        check(row['walks'] == old['records'] and row['marks'] == old['intervals'] + old['excluded']
              and row['down'] + row['up'] == old['pressure_guided']
              and row['down'] + row['up'] + row['flat'] == row['used'] <= row['marks']
              and row['with_pressure'] == (47 if year == '2022' else row['walks']),
              f'{year} training split')
    total = summed(cases.values(), fields)
    equal(total, dict(walks=289, with_pressure=247, marks=3733, used=3149, down=204,
                      flat=2741, up=204), 'Training totals')
    weights = read(TREES)
    keys(weights, ('base', 'trees'))
    check(len(weights['base']) == len(weights['trees']) == 3, 'Class count')
    # The fitted intercept uses weight 2 for each vertical sample.
    log = [math.log(total[k] * (1 if k == 'flat' else 2)) for k in ('down', 'flat', 'up')]
    for initial, forest, expected in zip(weights['base'], weights['trees'], log, strict=True):
        check(finite(initial) and abs(initial - (expected - sum(log) / 3)) < 1.e-10
              and len(forest) == 40, 'Class order, intercept or boosting rounds')
        for nodes in forest:
            tree(nodes, r['features'])


def confusion(rows):
    keys(rows, METHODS)
    base = rows['base']
    for method, row in rows.items():
        keys(row, [*FIELDS, 'confusion'])
        counts(row, FIELDS)
        m = row['confusion']
        check(type(m) is list and len(m) == 3 and all(type(r) is list and len(r) == 4
              and all(type(x) is int and x >= 0 for x in r) for r in m), 'Expected 3x4 counts')
        down, flat, up = map(sum, m)
        hit = m[0][0] + m[2][2]
        check(row['n'] == down + flat + up and row['changes'] == down + up
              and row['missing'] == sum(r[3] for r in m)
              and row['unavailable_changes'] == m[0][3] + m[2][3]
              and row['correct'] == hit + m[1][1] and row['detected'] == hit,
              f'{method} confusion totals')
        old = base['confusion']
        check(list(map(sum, old)) == [down, flat, up], 'Changed truth classes')
        if method == 'fallback':
            # The IMU can fill unavailable hybrid predictions only.
            hybrid = rows['hybrid']
            check(row['missing'] == 0 and row['loss'] == hybrid['loss']
                  and all(m[i][j] >= hybrid['confusion'][i][j] for i in range(3) for j in range(3)),
                  'Fallback replaced existing predictions')
        else:
            check([r[3] for r in m] == [r[3] for r in old], 'Changed pressure coverage')
        paired(base['correct'], row['correct'], row['gain'], row['loss'], row['n'] - row['missing'])
        # Even when totals cancel, the diagonal imposes minimum discordance by class.
        check(row['gain'] >= sum(max(0, m[i][i] - old[i][i]) for i in range(3))
              and (method != 'base' or row['gain'] == row['loss'] == 0), 'Impossible paired gains')


def endpoints():
    groups = report('endpoints', ('groups',), END)['groups']
    keys(groups, [*GROUPS, *YEARS, *prior.TASKS])
    for rows in groups.values():
        confusion(rows)
    for group, parts in GROUPS.items():
        for method in METHODS:
            rows = [groups[p][method] for p in parts]
            matrix = [[sum(r['confusion'][i][j] for r in rows) for j in range(4)] for i in range(3)]
            equal(groups[group][method], dict(summed(rows, FIELDS), confusion=matrix),
                  f'{group} {method} pooled counts')
    previous = read('floorflow/validation.json')['metrics']['constant']
    check(sum(previous[y]['recordings'] for y in YEARS) == previous['all']['recordings'] == 48,
          'Validation split')
    for year in (*YEARS, 'ipin'):
        old = previous['all' if year == 'ipin' else year]
        base = groups[year]['base']
        missing = previous['natural22'] if year in ('2022', 'ipin') else None
        check(base['n'] == old['references'] and base['changes'] == old['changed']
              and base['missing'] == (missing['references'] if missing else 0)
              and base['unavailable_changes'] == (missing['changed'] if missing else 0),
              f'{year} validation references')
    # NIST uses every non-launch marker on level walks but only completed
    # height spans on stairs and lifts. Each walk has one phone without pressure.
    heights = prior.report('scores', ('tasks', 'groups'))
    prior.heights(heights)
    for task, (_, _, spans) in prior.TASKS.items():
        truth, absent = [0] * 3, [0] * 3
        for row in heights['tasks'][task].values():
            s = row['scores']['base']
            for i, n in enumerate((s['down'], 0 if spans else s['references'], s['up'])):
                truth[i] += n
                if not row['pressure']:
                    absent[i] += n
        matrix = groups[task]['base']['confusion']
        check(list(map(sum, matrix)) == truth and [r[3] for r in matrix] == absent, task)
    return groups['ipin']['base']


def coherence(ipin):
    modes = report('coherence', ('modes',), COHERENCE)['modes']
    keys(modes, ('phone', 'research'))
    control = prior.report('transfer', ('counts', 'modes'))
    prior.transfer(control)
    fixtures = read('route_transfer/combined.json')['modes']
    vectors = ('before', 'after', 'gains', 'losses')
    for mode, row in modes.items():
        keys(row, ('counts', 'groups'))
        c, groups = row['counts'], row['groups']
        fields = ('ticks', 'affected', 'walks', 'affected_walks', 'no_barometer')
        keys(c, fields)
        counts(c, fields)
        old = control['counts']
        check(c['ticks'] == old['ticks'] and c['walks'] == old['walks']
              and c['no_barometer'] == c['walks'] - old['barometer']
              and c['affected_walks'] <= min(c['walks'], c['affected'])
              and bool(c['affected_walks']) == bool(c['affected'])
              and c['affected'] <= c['ticks'], 'Transfer coverage')
        ref = fixtures[mode]['groups']
        baseline = control['modes'][mode]['scores']['both']
        expected = {'all': (baseline['references'], [baseline[k] for k in ('floor_count', 'pass3', 'pass5')])}
        for group, key in [('pressure', 'strong_device'), ('no_pressure', 'weak_device'), ('change', 'change')]:
            expected[group] = (ref[key]['n'], [ref[key][k] for k in ('floor', 'pass3', 'final')])
        keys(groups, expected)
        for name, data in groups.items():
            keys(data, ['n', *vectors])
            counts(data, ['n'])
            n = data['n']
            check(n == expected[name][0] and data['before'] == expected[name][1], 'Old floor control')
            for k in vectors:
                v = data[k]
                check(type(v) is list and len(v) == 3 and all(type(x) is int for x in v)
                      and 0 <= v[1] <= v[2] <= v[0] <= n, 'Expected nested floor, 3m, 5m counts')
                check(all(x <= y for x, y in zip(v, groups['all'][k])), 'Invalid subset')
            for items in zip(*(data[k] for k in vectors), strict=True):
                paired(*items, n)
        for k in vectors:
            split = zip(groups['pressure'][k], groups['no_pressure'][k], strict=True)
            equal(groups['all'][k], [a + b for a, b in split], 'Pressure partition totals')
        check(groups['all']['n'] == groups['pressure']['n'] + groups['no_pressure']['n']
              and groups['no_pressure']['n'] == ipin['missing']
              and groups['all']['n'] == ipin['n'] + ref['2018']['n'], 'Validation denominators')


def main():
    training()
    coherence(endpoints())
    print('Verified 120 direction trees, 289 training records, 48 IPIN validation records, '
          '24 NIST streams and 63 transfer walks.')


if __name__ == '__main__':
    main()
