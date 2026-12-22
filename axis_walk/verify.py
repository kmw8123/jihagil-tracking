"""Audit aggregate arithmetic and replay commitments without access to private walks."""
import math
import re

from field16.verify import check, sources, verify_table
from . import HERE, MODES, decision, read, stamps


# Measured points exclude the launch. Bearing gaps are sensor gaps, not missing fixes.
GROUPS = {
    'development': (314, 11023, 6, 5510, 1, (242, 254, 210), (73, 182, 59, 15)),
    'regression': (210, 9438, 4, 4717, 2, (156, 134, 68), (90, 68, 52, 18)),
}
SEEDS = (4511, 3811, 8051)
CASES = ('hit', 'empty', 'available')


def documents():
    docs = {name: read(name) for name in (*GROUPS, 'terrain', 'preference', 'bearing',
                                          'choice', 'audit')}
    for doc in docs.values():
        sources(doc, HERE)
    terrain = 'terrain.py ../map_motion/surface.py ../uah_trial/plan.py ../field16/survey.py ' \
              '../vector_match/arc.py ../uah_trial/calibration.py'
    bearing = 'bearing.py ../field16/magnetic.py ../field16/prepare.py ../tracking/motion.py ' \
              '../tracking/train.py ../outage/cache.py ../uah_trial/odometry.py ../uah_trial/release.py ' \
              '../uah_trial/calibration.py ../uah_trial/convert.py ../uah_trial/survey.py ../uah_trial/development.py'
    preference = ('prepare.py ../vector_match/settle.py ../vector_match/carry.py '
                  '../vector_match/bounded-development.json ../vector_match/bounded-regression.json '
                  '../vector_match/learn.py ../vector_match/evaluate.py ../vector_match/rank.py '
                  '../vector_match/build.py ../map_motion/returning.py ../map_motion/preference.json '
                  '../map_motion/inputs.py ../map_motion/motion.py ../map_motion/stride.json '
                  '../map_motion/surface.py ../field16/prepare.py ../outage/cache.py '
                  'compute.py particles.py terrain.json bearing.json ../outage/replay.py '
                  'preference.py combine.py decision.py ../route_transfer/online.py '
                  '../field16/assessment.py ../tracking/train.py ' + terrain + ' ' + bearing)
    dev = (preference + ' evaluate.py preference.json ../map_motion/diagnose.py '
           '../vector_match/causes.json ../paired/score.py ../outage/evaluate.py '
           '../tracking/evaluate.py ../uah_trial/compare.py')
    expected = dict(terrain=terrain, bearing=bearing, preference=preference, development=dev,
                    regression=dev+' development.json choice.json',
                    choice='decision.py development.json preference.json',
                    audit='live.py audit.py regression.json choice.json')
    for key, names in expected.items():
        check(docs[key]['source'] == stamps(names), 'Incomplete provenance for '+key)
    return docs


def fits(docs):
    angle = docs['bearing']
    check(set(angle['groups']) == set(GROUPS), 'Missing bearing group')
    for group, (_, ticks, logs, prefix, missing, _, _) in GROUPS.items():
        check(angle['groups'][group] == dict(logs=logs, ticks=ticks, prefix=prefix, missing=missing),
              'Bearing coverage '+group)
    diagnostic = angle['diagnostic']
    check(set(diagnostic) == {'heading', 'velocity', 'corrected', 'calibrated'}, 'Bearing variants')
    for row in diagnostic.values():
        check(0 <= row['within3'] <= row['within5'] <= row['n'] == 242 and
              0 < row['directions'] <= row['n'] and 0 <= row['median_m'] <= row['p90_m'] < math.inf and
              0 <= row['yaw_median_deg'] <= row['yaw_p90_deg'] <= 180., 'Bearing diagnostic')
    terrain, bearing, pref = (docs[k]['folds'] for k in ('terrain','bearing','preference'))
    keys = {'1', '2', '4', 'None'}
    check(set(terrain) == set(bearing) == set(pref) == keys, 'Missing cross-fitting folds')
    support = docs['development']['methods']['angle']['modes']['none']['paired']['cloud']
    for key in keys:
        t, b, p = terrain[key], bearing[key], pref[key]
        routes = [i for i in (1, 2, 4) if str(i) != key]
        check(p['routes'] == t['routes'] == b['routes'] == routes, 'Wrong training routes')
        n = sum(support['route_'+str(i)]['n'] for i in routes)
        check(p['n'] == len(decision.PRIMARY)*n and p['records'] == len(routes)*2 and
              len(p['coefficients']) == 13 and all(map(math.isfinite, p['coefficients'])),
              'Preference fit dimensions')
        check(0 < b['chords'] <= n and round(math.degrees(b['radians']), 5) == b['degrees'],
              'Bearing fit units')
        check(t['rows'] == 2*t['positive'] > 0 and re.fullmatch('[a-f0-9]{64}',t['sha']),
              'Unbalanced terrain examples or missing weight digest')
        if key != 'None':
            check(0 <= t['correct'] <= t['validation'] == terrain['None']['rows']-t['rows'],
                  'Overlapping terrain examples')
    for folds, key in ((bearing,'chords'),(terrain,'rows'),(pref,'n')):
        check(sum(folds[k][key] for k in ('1','2','4')) == 2*folds['None'][key],
              'Fold totals '+key)


def table(row, old, group, names):
    n, ticks = GROUPS[group][:2]
    ref = {key:old[key]['medium'] for key in ('scores','screens')}
    verify_table(row, ref, n, ticks, names)
    support = old['paired']['medium']
    for name, score in row['scores'].items():
        check(score['missing'] == score['no_fix'] == 0 and
              score['level_changes'] == support['changed']['n'] and
              0 <= score['changes_joint'] <= score['level_changes'] and
              score['xy_count'] == score['pass5']+score['wrong_floor_only'] and
              0 <= score['median_m'] <= score['p90_m'] < math.inf, 'Score partition '+name)
        for field, count in (('joint_3m_pct','pass3'),('floor_pct','floor_count'),
                             ('horizontal_5m_pct','xy_count')):
            check(score[field] == round(100*score[count]/n,2), 'Incorrect rate '+field)
        for width in (1,4):
            count = row['screens'][name]['reverse_'+str(width)]
            check(0 <= count <= ticks-2*width, 'Reversal count')
        if name == 'prior':
            continue
        paired = row['paired'][name]
        check(set(paired) == set(support), 'Missing paired subsets')
        for subset, before in support.items():
            item = paired[subset]
            check(item['n'] == before['n'] and item['before'] == before['after'],
                  'Changed population or medium baseline '+subset)
        check(paired['changed']['after'] == score['changes_joint'], 'Level-change successes')


def recovery(method, causes, group):
    # The historical split was computed before the bounded-medium control existed.
    subsets = method['without_wifi']
    names = (*CASES, 'empty_change')
    counts = tuple(causes[k]['n'] for k in CASES)+(causes['empty']['changed'],)
    check(counts == GROUPS[group][-1] and set(subsets) == {*names,'all'},
          'Old error population '+group)
    for k, expected in zip(names, counts, strict=True):
        check(subsets[k]['n'] == expected, 'Historical subset '+k)
    total = subsets['all']
    check(total['n'] == causes['all']['n'] == GROUPS[group][0], 'No-Wi-Fi denominator')
    for item in subsets.values():
        check(set(item) == {'n','first','near',*decision.NAMES} and
              all(type(v) is int and 0 <= v <= item['n'] for v in item.values()) and
              item['first'] <= item['near'], 'Invalid recovery counts')
    for key, value in total.items():
        check(sum(subsets[k][key] for k in CASES) == value and
              subsets['empty_change'][key] <= subsets['empty'][key], 'Recovery partition '+key)
    for name in decision.NAMES:
        perf = method['modes']['none']['scores'][name]
        check(total[name] == perf['pass5'] and subsets['empty_change'][name] <= perf['changes_joint'],
              'Recovered total differs from displayed result '+name)


def chords(doc, group, causes):
    check(set(doc['chords']) == {'1','3','6'}, 'Chord widths')
    for width, n in zip(('1','3','6'), GROUPS[group][5], strict=True):
        pairs = doc['chords'][width]
        check(set(pairs) == {'prior','angle'}, 'Chord variants')
        for r in pairs.values():
            check(0 <= r['pass3'] <= r['pass5'] <= r['n'] == n and 0 < r['directions'] <= n and
                  0 <= r['median_m'] <= r['p90_m'] < math.inf and 0 <= r['yaw_deg'] <= 180.,
                  'Invalid chord statistics '+width)
    old = causes['all']['vector']
    prior = doc['chords']['1']['prior']
    check((prior['n'], prior['pass5']) == (old['n'], old['pass5']), 'Earlier chord baseline')


def verify():
    docs = documents()
    choice = docs['choice']
    check(decision.choose(docs['development']['methods']['angle']['modes']) ==
          {k:choice[k] for k in ('options','view')} and choice == decision.propose(),
          'Selection did not come from development')
    fits(docs)
    historical = read('../vector_match/causes')
    sources(historical, HERE.parent/'vector_match')
    controls = {}
    for group in GROUPS:
        doc = docs[group]
        bounded = read('../vector_match/bounded-'+group)
        sources(bounded, HERE.parent/'vector_match')
        check(bounded['choice']['selected'] == 'medium' and set(bounded['modes']) == set(MODES),
              'Bounded control')
        old = controls[group] = bounded['modes']
        check(historical[group]['hit']['n'] == old['none']['scores']['prior']['pass5'],
              'Earlier control')
        check(set(doc['methods']) == {'angle','old','flat'}, 'Missing ablation')
        for method in doc['methods'].values():
            check(set(method['modes']) == set(MODES), 'Missing schedule')
            for m, row in method['modes'].items():
                table(row, old[m], group, decision.NAMES[1:])
            recovery(method, historical[group], group)
        chords(doc, group, historical[group])
    audit = docs['audit']
    selected = decision.selected()
    check(audit['selected'] == selected and tuple(audit['seeds']) == SEEDS and
          set(audit['modes']) == set(MODES), 'Changed random replay protocol')
    for mode, sample in audit['modes'].items():
        check(sample['ticks'] == GROUPS['regression'][1] and
              0 <= sample['median_ms'] <= sample['p95_ms'] < math.inf, 'Replay timing '+mode)
        variants = [str(s) for s in (SEEDS if mode in decision.PRIMARY else SEEDS[:1])]
        table(sample['table'], controls['regression'][mode], 'regression', variants)
        ref = docs['regression']['methods']['angle']['modes'][mode]
        for key in ('scores','screens','paired'):
            check(sample['table'][key][variants[0]] == ref[key][selected], 'Replay parity '+mode)
    print('Verified 314 development and 210 regression points, 6 schedules, 3 ablations, '
          '68 historical empty cases and 3 primary replay seeds.')


if __name__ == '__main__':
    verify()
