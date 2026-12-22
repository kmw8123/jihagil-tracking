"""Offline consistency checks on public aggregates, without replay or private inputs.

Run with python -B -O -S -m perfloc_track.verify. The archive identifier is
pinned here. The archive itself and the underlying estimates are never read.
"""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = '782afd223d53e6e27002f24ac4c6f6c4bf442333b27632d642b1b35010f7c240'
MODEL = 'models/ipin2025/speed.npz'
SPEED = '0202bd198a067bcbfb4b2892140f92a136e3c1c67b717b6a491052aaeb3ec3fc'
COMMON = set("""archive perfloc_track/raw.py perfloc_source/reference.py perfloc_source/stage.py
    perfloc_source/sensors.py perfloc_source/inspect_development.py perfloc_source/channels.json
    perfloc_track/marks.py tracking/motion.py""".split())
HEIGHT = COMMON | set("""perfloc_track/turns.py perfloc_track/score.py perfloc_track/PLAN.md
    perfloc_source/height.py perfloc_source/height.json""".split())
SOURCES = {
    'scores': HEIGHT,
    'direction': HEIGHT | {'perfloc_track/direction.py'},
    'horizontal': COMMON | {'perfloc_track/horizontal.py', MODEL},
    'transfer': HEIGHT | set("""perfloc_track/transfer.py recovery/guard.py route_transfer/combined.json
        route_transfer/combined.py recorder_channels/replay.py""".split()),
}
DEVICES = {'LG': 'LG G4', 'Samsung': 'Samsung Galaxy S6',
           'Nexus': 'Motorola Nexus 6', 'OnePlus': 'OnePlus 2'}
# Counts after excluding only the launch: all markers, normal walking, vertical spans.
TASKS = {'AS1': (293, 40, 0), 'AS2': (293, 40, 0), 'AS3': (86, 51, 0),
         'AS4': (182, 0, 18), 'AS5': (18, 0, 6), 'AS6': (165, 0, 0)}
VARIANTS = ('base', 'fast', 'slow', 'quiet', 'both')
TOTALS = 'references within_1m within_1_5m segments right_direction missing gained lost'.split()
PULSES = 'spans correct no_onset opposite mixed repeated_correct onsets outside'.split()
XY = 'references pass3 pass5 missing'.split()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    result = dict(pairs)
    check(len(result) == len(pairs), 'Duplicate JSON key')
    return result


def content(name):
    path = ROOT / name
    check(path.resolve() == path, 'Redirected dependency')
    raw = path.read_bytes()
    return raw if name == MODEL else raw.replace(b'\r\n', b'\n')


def read(name):
    return json.loads(content(name), object_pairs_hook=unique)


def keys(obj, names):
    check(type(obj) is dict and obj.keys() == set(names), 'Unexpected or missing report fields')


def counts(row, fields):
    check(all(type(row[k]) is int and row[k] >= 0 for k in fields), 'Invalid count')


def summed(rows, fields):
    return {k: sum(r[k] for r in rows) for k in fields}


def equal(a, b, where):
    # Comparisons must distinguish e.g. 0, 0.0 and false.
    left = json.dumps(a, sort_keys=True, allow_nan=False)
    right = json.dumps(b, sort_keys=True, allow_nan=False)
    check(left == right, where)


def report(name, fields):
    obj = read(f'perfloc_track/{name}.json')
    keys(obj, ['source', *fields])
    keys(obj['source'], SOURCES[name])
    # Only read the known source set above, never a path supplied by JSON.
    for k in SOURCES[name]:
        expected = ARCHIVE if k == 'archive' else hashlib.sha256(content(k)).hexdigest()
        check(obj['source'][k] == expected, f'{name} stale source {k}')
    if 'tasks' in fields:
        keys(obj['tasks'], TASKS)
    return obj


def paired(old, new, gain, loss, n):
    check(new - old == gain - loss and gain <= n - old and loss <= old, 'Invalid paired delta')


def heights(obj):
    controls = read('perfloc_source/height.json')
    channels = read('perfloc_source/channels.json')
    keys(controls, ('AS4', 'AS5'))
    for row in controls.values():
        keys(row, DEVICES)
    check(channels['streams'] == 24 and channels['streams_with_channel']['pressure'] == 18,
          'Development coverage')
    cases = obj['tasks']
    extra = ['up', 'down', 'right_up', 'right_down', 'within_1m_change', 'changed']
    for task, (n, _, spans) in TASKS.items():
        keys(cases[task], DEVICES)
        for device, row in cases[task].items():
            keys(row, ('pressure', 'fits', 'fits_quiet', 'scores'))
            counts(row, ('pressure', 'fits', 'fits_quiet'))
            samples = channels['by_scenario_device'][task][DEVICES[device]]['pressure']
            check(row['pressure'] == samples and bool(samples) == (device != 'OnePlus'), 'Pressure')
            check(row['fits'] == row['fits_quiet'] == (45 if task == 'AS4' and samples else 0),
                  'Switchback fits')
            scores = row['scores']
            keys(scores, VARIANTS)
            base = scores['base']
            if task in controls:
                prior = controls[task][device]
                equal({k: (samples if k == 'pressure' else base[k]) for k in prior},
                      prior, 'Historical height control changed')
            for key, s in scores.items():
                keys(s, TOTALS + extra + ['median_m', 'p90_m', 'late_bias_m'])
                counts(s, TOTALS + extra)
                check(s['references'] == n and s['missing'] == (0 if samples else n)
                      and s['within_1m'] <= s['within_1_5m'] <= n - s['missing'], 'Height coverage')
                check(s['segments'] == spans and s['up'] == s['down'] == spans // 2
                      and s['right_up'] <= s['up']
                      and s['right_down'] <= s['down'] and s['within_1m_change'] <= spans
                      and s['right_up'] + s['right_down'] == s['right_direction'], 'Vertical spans')
                for f in ('median_m', 'p90_m', 'late_bias_m'):
                    check(s[f] is None or type(s[f]) in (float, int) and math.isfinite(s[f]), f)
                if samples:
                    check(0 <= s['median_m'] <= s['p90_m'], 'Height quantiles')
                else:
                    check(not any(s[f] for f in ('right_direction', 'within_1m_change', 'changed'))
                          and s['median_m'] is s['p90_m'] is s['late_bias_m'] is None, 'Missing height')
                paired(base['within_1m'], s['within_1m'], s['gained'], s['lost'], n - s['missing'])
                if key == 'base' or not s['changed']:
                    check(not (s['changed'] or s['gained'] or s['lost']), 'Changes without edits')
                    equal(s, base, 'Unchanged height track')
    groups = dict(stairs=['AS4'], lift=['AS5'], other=['AS1', 'AS2', 'AS3', 'AS6'], all=TASKS)
    keys(obj['groups'], groups)
    for group, tasks in groups.items():
        rows = [r for t in tasks for r in cases[t].values()]
        keys(obj['groups'][group], ('all', 'equipped'))
        for scope, subset in [('all', rows), ('equipped', [r for r in rows if r['pressure']])]:
            expected = {k: summed([r['scores'][k] for r in subset], TOTALS) for k in VARIANTS}
            equal(obj['groups'][group][scope], expected, f'Height totals {group} {scope}')


def direction(obj, cases):
    keys(obj['equipped'], TASKS)
    for task, rows in obj['tasks'].items():
        keys(rows, DEVICES)
        for device, row in rows.items():
            keys(row, ('base', 'both', 'equipped'))
            check(row['equipped'] is bool(cases[task][device]['pressure']), 'Direction availability')
            for k in ('base', 'both'):
                pulse = row[k]
                keys(pulse, PULSES)
                counts(pulse, PULSES)
                check(sum(pulse[f] for f in ('correct', 'no_onset', 'opposite', 'mixed'))
                      == pulse['spans'] == TASKS[task][2], 'Direction span accounting')
                inside = pulse['onsets'] - pulse['outside']
                least = pulse['correct'] + pulse['repeated_correct'] + pulse['opposite'] + 2*pulse['mixed']
                check(inside >= least and (pulse['mixed'] + pulse['opposite'] or inside == least)
                      and (pulse['correct'] or not pulse['repeated_correct'])
                      and (row['equipped'] or not pulse['onsets']), 'Pulse accounting')
        equal(obj['equipped'][task], {k: summed([r[k] for r in rows.values() if r['equipped']], PULSES)
              for k in ('base', 'both')}, 'Direction totals')


def horizontal(obj):
    counts(obj, ('walks', 'prefix_checks'))
    check(obj['source'][MODEL] == SPEED and obj['walks'] == 6 and obj['prefix_checks'] == 24,
          'Speed model or coverage')
    groups = ('all', 'normal')
    variants = ('zero', 'ipin')

    def totals(rows):
        return {g: {k: summed([r[g][k] for r in rows], XY) for k in variants} for g in groups}

    for task, data in obj['tasks'].items():
        keys(data, ('devices', *groups))
        keys(data['devices'], DEVICES)
        for device, row in data['devices'].items():
            keys(row, groups)
            for g, n in zip(groups, TASKS[task][:2]):
                keys(row[g], variants)
                for key, r in row[g].items():
                    keys(r, XY)
                    counts(r, XY)
                    missing = {'Samsung': 1, 'Nexus': 2}.get(device, 0) if (
                        task == 'AS2' and g == 'all' and key == 'ipin') else 0
                    check(r['references'] == n and r['missing'] == missing
                          and r['pass3'] <= r['pass5'] <= n - missing, 'Horizontal coverage')
                    check(all(r[f] <= row['all'][key][f] for f in XY), 'Invalid subset')
                equal(row[g]['zero'], data['devices']['LG'][g]['zero'], 'Static control')
        equal({g: data[g] for g in groups}, totals(list(data['devices'].values())), task)
    devices = {d: totals([r['devices'][d] for r in obj['tasks'].values()]) for d in DEVICES}
    equal(obj['devices'], devices, 'Horizontal device totals')
    equal({g: obj[g] for g in groups}, totals(list(devices.values())), 'Horizontal totals')


def transfer(obj):
    c = obj['counts']
    equal(c, dict(walks=63, ticks=56533, barometer=51, switchback_walks=14, fits=42,
                  adjusted_walks=14, fits_quiet=42), 'IPIN coverage')
    prior = read('route_transfer/combined.json')['modes']
    keys(obj['modes'], ('phone', 'research'))
    for mode, row in obj['modes'].items():
        keys(row, ('scores', 'changed', 'paired'))
        base = prior[mode]['scores']
        equal(row['scores']['base'], base, 'Previous IPIN scores')
        for f in ('walks', 'ticks'):
            check(prior[mode]['counts'][f] == c[f], 'Previous IPIN coverage')
        keys(row['scores'], VARIANTS)
        keys(row['paired'], VARIANTS)
        edits = row['changed']
        keys(edits, [x + suffix for x in VARIANTS for suffix in ('', '_walks')])
        counts(edits, edits)
        for k, r in row['scores'].items():
            check(edits[k + '_walks'] <= min(c['barometer'], edits[k]) and edits[k] <= c['ticks']
                  and bool(edits[k]) == bool(edits[k + '_walks']) and (k != 'base' or not edits[k]),
                  'IPIN edits')
            # These five variants had no marker-level changes, even though
            # the floor display did change between measured checkpoints.
            equal(r, base, 'IPIN marker results changed')
            fields = {'floor': 'floor_count', 'joint3': 'pass3', 'joint5': 'pass5'}
            keys(row['paired'][k], fields)
            for label, field in fields.items():
                p = row['paired'][k][label]
                keys(p, ('gain', 'loss'))
                counts(p, p)
                paired(base[field], r[field], p['gain'], p['loss'], r['references'])
                check(p['gain'] == p['loss'] == 0, 'IPIN offsetting gains and losses')
            check(r['references'] == 691 and r['no_fix'] == r['missing'] == 0
                  and r['joint'] == r['pass5'] and r['pass3'] <= r['pass5']
                  and r['floor_count'] == r['pass5'] + r['wrong_xy_only']
                  and r['xy_count'] == r['pass5'] + r['wrong_floor_only']
                  and r['floor_count'] + r['wrong_floor_only'] + r['wrong_both'] == 691,
                  'IPIN outcome totals')
            for label, field in (('joint_pct', 'pass5'), ('joint_3m_pct', 'pass3'),
                                 ('floor_pct', 'floor_count'), ('horizontal_5m_pct', 'xy_count')):
                check(r[label] == round(100 * r[field] / r['references'], 2), 'IPIN percentage')


def main():
    scores = report('scores', ('tasks', 'groups'))
    heights(scores)
    horizontal(report('horizontal', ('walks', 'prefix_checks', 'tasks', 'devices', 'all', 'normal')))
    transfer(report('transfer', ('counts', 'modes')))
    direction(report('direction', ('tasks', 'equipped')), scores['tasks'])
    print('Verified 4 aggregate reports: 6 scenarios, 24 streams, 18 with pressure, 63 IPIN walks.')


if __name__ == '__main__':
    main()
