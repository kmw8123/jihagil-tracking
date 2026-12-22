"""Verify public route-transfer aggregates offline with only the standard library.

This checks the published counts and dependencies, not the private weights,
trajectory prefixes, or bootstrap draws themselves. No data cache is needed.
"""
from pathlib import Path
import hashlib
import json
import math
import re

HERE = Path(__file__).resolve().parent
YEARS = ('2018', '2019', '2020', '2022', '2025')
SITES = ('CAR', 'UJITI', 'UJIUB')
MODES = ('research', 'phone', 'external')
BINS = ('adjacent', 'skipped', 'linked', 'disconnected', 'unseen', 'vertical')
VIEWS = {
    'metrics': 'baseline standard loose strict single long decay',
    'followup': 'baseline main strict open single long',
    'bounds': 'baseline main refresh distance smooth lead',
    'motion': 'baseline refresh main brake turn target drift',
}

# Allow only the dependencies declared by the report generators.
TRAIN = set("""PLAN.md MODEL.md field.py train.py ../signal_sequence/prepare.py
    ../signal_sequence/history.py ../sequence_match/samples.py
    ../corridor_bank/crossfit.py ../aihub71420/advantage_data.py""".split())
INPUT = TRAIN | set("""site17.py infer.py policy.py DECISION.md training.json
    ../radio_shadow/display.py ../radio_shadow/display.json ../radio_shadow/live.py
    ../radio_shadow/live_check.py ../radio_shadow/live.json ../transfer17/combined.json
    ../signal_sequence/early.py""".split())
EVAL = INPUT | set("""inputs.json coverage.py evaluate.py ../tracking/train.py
    ../signal_match/score.py ../paired/score.py ../tracking/evaluate.py
    ../recorder_channels/evaluate.py""".split())
FOLLOW = EVAL | {'FOLLOWUP.md', 'consensus.py', 'followup.py', 'metrics.json'}
SOURCES = {
    'training.json': TRAIN, 'inputs.json': INPUT, 'metrics.json': EVAL,
    'followup.json': FOLLOW, 'bounds.json': FOLLOW | {'BOUNDS.md', 'bounded.py', 'followup.json'},
    'diagnostic.json': EVAL | {'diagnostic.py'},
}
SOURCES['motion.json'] = SOURCES['bounds.json'] | {'MOTION.md', 'motion.py', 'bounds.json'}
SOURCES['online.json'] = SOURCES['motion.json'] | {'motion.json', 'online.py', 'online_check.py', 'STREAM.md'}
SOURCES['levels.json'] = SOURCES['online.json'] | {
    'online.json', 'LEVELS.md', 'SETTLE.md', 'HANDOFF.md', 'levels.py', '../level_sequence/consensus.py'}
SOURCES['combined.json'] = SOURCES['levels.json'] | {
    'levels.json', 'combined.py', 'handoff.py', '../magnetic_visits/strata.py'}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def unique(pairs):
    obj = dict(pairs)
    check(len(obj) == len(pairs), 'duplicate JSON key')
    return obj


def digest(name):
    path = (HERE / name).resolve()
    check(path.is_relative_to(HERE.parent) and path.suffix in ('.py', '.json', '.md'),
          'unexpected source path')
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def read(name):
    obj = json.loads((HERE / name).read_text('utf8'), object_pairs_hook=unique)
    if name in SOURCES:
        check(set(obj['source']) == SOURCES[name], name + ': dependency list')
        for key, value in obj['source'].items():
            check(digest(key) == value, name + ': stale ' + key)
    return obj


def counts(row, fields, where):
    check(set(row) == set(fields.split()) and all(type(k) is int and k >= 0 for k in row.values()), where)


def training(tr, inputs):
    data, atlas = tr['counts'], inputs['counts']
    check(set(tr) == {'source', 'counts', 'sizes', 'weights'}
          and set(inputs) == {'source', 'counts', 'external', 'archive'}, 'survey metadata')
    check(set(data) == set(YEARS) and set(atlas) == set(YEARS + SITES), 'survey split')
    check(set(inputs['external']) == set(SITES) and
          inputs['archive'] == '4c5c5c890a66760c9d809b0054cc401443f22c75731adfa327cb4545ff700377',
          '2017 release')
    check(re.fullmatch('[0-9a-f]{64}', tr['weights']) and set(tr['sizes']) == {'joint', 'motion'},
          'model metadata')
    for site, row in atlas.items():
        counts(row, 'references cells checks ticks', site)
        check(row['cells'] > 0 and row['ticks'] > 0, site + ': empty map')
    for site, walks, marks, levels, queries in zip(
            YEARS, (22, 50, 78, 89, 72), (299, 478, 1230, 1249, 776),
            (299, 478, 1223, 1182, 776), (15, 9, 13, 24, 2)):
        check(atlas[site]['references'] == walks and atlas[site]['checks'] == 2*queries, site)
        check(set(data[site]) == {'route_joint', 'route_motion', 'session_joint', 'session_motion'}, site)
        for key, row in data[site].items():
            counts(row, 'walks marks levels pairs near available', site + '/' + key)
            check((row['walks'], row['marks'], row['levels']) == (walks, marks, levels)
                  and row['available'] <= min(levels, row['near'])
                  and 0 < row['near'] <= row['pairs'] <= 3*8*levels, site + '/' + key + ': training counts')
    for mode, expected in [('joint', 182534), ('motion', 180392)]:
        total = sum(row[fold + '_' + mode]['pairs'] for row in data.values() for fold in ('route', 'session'))
        check(total == expected and tr['sizes'][mode] == dict(features=31, pairs=total), mode + ': model size')
    for site, walks, queries, marks, gaps in zip(SITES, (9, 4, 12), (3, 2, 4), (441, 420, 690), (0, 0, 13)):
        ext, a = inputs['external'][site], atlas[site]
        check(set(ext) == {'train', 'validation'}, site + ': development split')
        for part, suffix in [('train', 'markers'), ('validation', 'missing')]:
            r = ext[part]
            counts(r, 'walks ticks magnetic wifi gyro ' + suffix, site + '/' + part)
            check(r['gyro'] <= r['walks'] and 0 < r['magnetic'] <= r['ticks'] and r['wifi'] > 0, site)
        t, v = ext['train'], ext['validation']
        check(t['walks'] == walks == a['references'] and t['markers'] == marks
              and v['walks'] == queries == a['checks'] and v['ticks'] == a['ticks']
              and v['missing'] == gaps, site + ': external surveys')
    check(sum(a['ticks'] for a in atlas.values()) == 2*56533 + 14739
          and sum(atlas[k]['ticks'] for k in SITES) == 14739, 'forecast lengths')


def previous(reports):
    display = read('../radio_shadow/display.json')
    live = read('../radio_shadow/live.json')
    old = read('../transfer17/combined.json')['scores']
    r = reports['research']
    base = r['scores']['baseline']
    aliases = {'horizontal5': 'xy_count', 'changes': 'level_changes'}
    for k, value in display['scores']['gentle'].items():
        if k != 'vs_baseline':
            check(base[aliases.get(k, k)] == value, 'gentle: ' + k)
    for key in ('ticks', 'reverse', 'reverse_2s'):
        check(display['motion']['gentle'][key] == r['motion']['baseline'][key], 'gentle motion')
    for year in YEARS:
        a = display['subsets']['gentle']['subsets'][year]
        b = r['groups'][year]
        check(a['count'] == b['n'] and a['pass5'] == b['pass5']['baseline']
              and a['wrong_xy_only'] + a['pass5'] == b['levels'], year + ': gentle')
    check(live['scores'] == reports['phone']['scores']['baseline'], 'phone control')
    # The 2017 speed cap changed the tail of the error distribution.
    ext = reports['external']
    for key, count in old['all'].items():
        if type(count) is int:
            check(ext['scores']['baseline'][key] == count, '2017 control: ' + key)
    for site in (*SITES, 'change'):
        a, b = old[site], ext['groups'][site]
        check((a['references'], a['floor_count'], a['pass5']) ==
              (b['n'], b['levels'], b['pass5']['baseline']), site + ': 2017 control')


def score(s, base, where):
    rates = {'joint_pct': 'pass5', 'joint_3m_pct': 'pass3', 'floor_pct': 'floor_count',
             'horizontal_5m_pct': 'xy_count'}
    raw = {k: v for k, v in s.items() if k not in rates and k not in ('median_m', 'p90_m')}
    counts(raw, 'references joint no_fix level_changes changes_joint pass5 wrong_xy_only '
           'wrong_floor_only wrong_both missing floor_count xy_count pass3', where)
    n = s['references']
    check(all(s[k] == base[k] for k in ('references', 'floor_count', 'missing', 'level_changes'))
          and s['pass3'] <= s['pass5'] == s['joint'] and s['missing'] == s['no_fix']
          and s['pass5'] + s['wrong_xy_only'] == s['floor_count']
          and s['pass5'] + s['wrong_floor_only'] == s['xy_count']
          and s['floor_count'] + s['wrong_floor_only'] + s['wrong_both'] + s['missing'] == n,
          where + ': cross-tab')
    check(0 <= s['median_m'] <= s['p90_m'] and math.isfinite(s['p90_m'])
          and all(s[k] == round(100*s[v]/n, 2) for k, v in rates.items()), where + ': rates')


def paired(diff, s, base, routes, where):
    check(set(diff) == {'3', '5'}, where + ': radii')
    for radius, row in diff.items():
        before, after = base['pass'+radius], s['pass'+radius]
        delta = after - before
        counts({k:v for k,v in row.items() if k not in ('delta_pp', 'resample_pp')},
               'gain loss better_routes worse_routes', where)
        gain, loss = row['gain'], row['loss']
        up, down = row['better_routes'], row['worse_routes']
        lo, hi = row['resample_pp']
        check(gain - loss == delta and gain <= s['floor_count'] - before and loss <= before
              and row['delta_pp'] == round(100*delta/s['references'], 4)
              and up <= gain and down <= loss and up + down <= routes
              and (up > 0 or delta <= 0) and (down > 0 or delta >= 0) and -100 <= lo <= hi <= 100,
              where + ': paired ' + radius + 'm')
        if s is base or not (up or down):
            check(lo == hi == 0 and (s is not base or gain == loss == 0), where + ': self comparison')


def partition(rows, names, total, where):
    """Sum every leaf of a nested count table across a disjoint partition."""
    def walk(items, target):
        if isinstance(target, dict):
            for k, child in target.items():
                walk([v[k] for v in items], child)
        else:
            check(sum(items) == target, where + ': ' + ','.join(names))
    walk([rows[k] for k in names], total)


def comparison(name, mode, report, ref, views=None, all_cuts=False):
    outside = mode == 'external'
    n, walks, routes, ticks, gaps = (607, 9, 5, 14739, 13) if outside else (691, 63, 25, 56533, 0)
    sites = SITES if outside else YEARS
    where = name + '/' + mode
    keys = set(VIEWS[name].split() if views is None else views)
    scores, groups, motion = report['scores'], report['groups'], report['motion']
    base = scores['baseline']
    check((report['walks'], report['routes'], report['checks']) == (walks, routes, n if all_cuts else walks)
          and set(scores) == set(motion) == set(report['paired']) == keys, where + ': coverage')
    check(base == ref['scores']['baseline'] and motion['baseline'] == ref['motion']['baseline']
          and base['references'] == n, where + ': baseline')
    for key, s in scores.items():
        label = where + '/' + key
        score(s, base, label)
        paired(report['paired'][key], s, base, routes, label)
        m = motion[key]
        counts(m, 'ticks reverse reverse_2s missing' + (' requests' if key != 'baseline' else ''), label)
        check(m['ticks'] == ticks and m['missing'] == gaps
              and max(m['reverse'], m['reverse_2s'], m.get('requests', 0)) <= ticks, label + ': motion')
    special, subset = ('unrepeated_walk', SITES[1:]) if outside else ('hand', YEARS[:2])
    check(set(groups) == set((*sites, *BINS, 'novel', 'change', 'below', special)), where + ': groups')
    for tag, row in groups.items():
        old = ref['groups'][tag]
        counts({k:v for k,v in row.items() if k != 'pass5'}, 'n levels', where + ': ' + tag)
        check(set(row['pass5']) == keys and 0 <= row['levels'] <= row['n'] <= n
              and all(type(h) is int and 0 <= h <= row['levels'] for h in row['pass5'].values())
              and all(row[k] == old[k] for k in ('n', 'levels'))
              and row['pass5']['baseline'] == old['pass5']['baseline'], where + ': ' + tag)
    total = dict(n=n, levels=base['floor_count'], pass5={k:s['pass5'] for k,s in scores.items()})
    partition(groups, sites, total, where)
    partition(groups, BINS, total, where)
    partition(groups, BINS[1:], groups['novel'], where)
    partition(groups, subset, groups[special], where)
    check(groups['change']['n'] == base['level_changes'] and
          groups['change']['pass5'] == {k:s['changes_joint'] for k,s in scores.items()}, where + ': changes')


def window(row, where):
    n, current, history = row['n'], row['current'], row['history']
    counts({k:v for k,v in row.items() if k not in ('current', 'history')}, 'n history_extra', where)
    fields = 'available any_near stored_near top_near top_far top60_near top60_far top80_near top80_far'
    counts(current, fields, where)
    counts(history, fields + ' any_tick60_near any_tick60_far any_tick80_near any_tick80_far', where)
    check(row['history_extra'] == history['any_near'] - current['any_near']
          and all(current[k] <= history[k] for k in ('available', 'any_near', 'stored_near')),
          where + ': historical opportunities')
    for x in (current, history):
        check(x['top_near'] + x['top_far'] == x['available'] <= n
              and x['top_near'] <= x['any_near'] <= min(x['stored_near'], x['available'])
              and x['stored_near'] <= n, where + ': candidate availability')
        for side in ('_near', '_far'):
            check(x['top80'+side] <= x['top60'+side] <= x['top'+side], where + ': confidence')
            for threshold in ('60', '80'):
                count = history['any_tick'+threshold+side]
                check(x['top'+threshold+side] <= count <= history['any_tick60'+side] <= history['available']
                      and (side == '_far' or count <= history['any_near']), where + ': per-tick winner')


def diagnostic(mode, d, ref):
    groups, base = d['groups'], ref['scores']['baseline']
    names = set(ref['groups']).difference(YEARS, SITES)
    check(d['walks'] == ref['walks'] and set(groups) == names | {'all'}, mode + ': diagnostic coverage')
    for tag, rows in groups.items():
        line = ref['groups'].get(tag)
        n, correct, hits = ((line['n'], line['levels'], line['pass5']['baseline']) if line else
                            (base['references'], base['floor_count'], base['pass5']))
        missing = rows['missing']['n']
        check(set(rows) == {'success', 'xy_miss', 'wrong_floor', 'missing'} and
              rows['success']['n'] == hits and rows['xy_miss']['n'] == correct - hits and
              rows['wrong_floor']['n'] == n - correct - missing and missing <= base['missing']
              and (tag != 'all' or missing == base['missing']), mode + ': outcomes ' + tag)
        for label, row in rows.items():
            window(row, '/'.join((mode, tag, label)))
            if label == 'missing':
                check(not any(row['history'].values()), mode + ': unavailable screen')
    partition(groups, BINS, groups['all'], mode)
    partition(groups, BINS[1:], groups['novel'], mode)


def floors(online):
    modes = read('levels.json')['modes']
    check(set(modes) == {'research','external'}, 'radio floor correction on unsupported mode')
    views = {'baseline','main','no_pair','wider','always','settled','return_guard','sustained','witnessed',
             'handoff','delay','brief','broad','debounce'}
    for mode, report in modes.items():
        r = report['results']
        n = (63, 63, 12, 25) if mode == 'research' else (9, 6, 2, 5)
        check(tuple(report[k] for k in ('walks','checks','enabled','routes')) == n, 'level roster')
        base = online[mode]['scores']
        check(set(r) == views and r['baseline']['scores'] == base, mode + ': level control')
        for key, row in r.items():
            tag = mode + '/' + key
            x = row['scores']
            score(x, dict(base, floor_count=x['floor_count']), tag)
            paired(row['changes'], x, base, n[3], tag)
            m = row['motion']
            counts(m, 'ticks altered switches returns returns30 episodes confirmed', tag)
            check(m['ticks'] == online[mode]['motion']['ticks']
                  and m['returns'] <= m['returns30'] <= m['switches'] < m['ticks']
                  and m['confirmed'] <= m['episodes'] <= m['altered'] <= m['ticks']
                  and (key != 'baseline' or m['altered'] == 0), tag + ': reversals')
            gain, loss = row['level_gain'], row['level_loss']
            check(all(x[k] == base[k] for k in ('median_m','p90_m','xy_count'))
                  and 0 <= gain <= base['references']-base['floor_count']-base['missing']
                  and 0 <= loss <= base['floor_count'] and gain-loss == x['floor_count']-base['floor_count']
                  and x['changes_joint'] <= row['first_floor'] <= x['level_changes']
                  and all(y['gain'] <= gain and y['loss'] <= loss for y in row['changes'].values()),
                  tag + ': level totals')


def combined(reports):
    data = read('combined.json')['modes']
    levels = read('levels.json')['modes']
    check(set(data) == set(MODES), 'combined roster')
    for mode, row in data.items():
        ref = reports['metrics'][mode]
        enabled = 0 if mode == 'phone' else levels[mode]['enabled']
        check(row['counts'] == dict(walks=ref['walks'], ticks=ref['motion']['baseline']['ticks'],
                                     enabled=enabled, routes=ref['routes']), mode + ': final count')
        base = row['base']
        scores = row['scores']
        expected = (reports['online'][mode]['scores'] if mode == 'phone'
                    else levels[mode]['results']['handoff']['scores'])
        check(scores == expected and base == ref['scores']['baseline'], mode + ': final replay')
        paired(row['paired'], scores, base, ref['routes'], mode)
        total = dict(n=scores['references'], base=base['pass5'], final=scores['pass5'],
                     floor=scores['floor_count'], pass3=scores['pass3'])
        g = row['groups']
        extra = {'weak_device','strong_device','single_level','multi_level'}
        if mode != 'external':
            extra.add('gap30')
            check(g['gap30']['n'] == 231, mode + ': GNSS slice')
        check(set(g) == set(ref['groups']) | extra, mode + ': slices')
        for k,v in g.items():
            counts(v, 'n base final floor pass3', mode + ': slice ' + k)
            check(v['base'] <= v['n'] and v['pass3'] <= v['final'] <= v['floor'] <= v['n'],
                  mode + ': slice ' + k)
            if k in ref['groups']:
                old = ref['groups'][k]
                check(v['n'] == old['n'] and v['base'] == old['pass5']['baseline'], mode + ': base ' + k)
        for sets in (BINS, SITES if mode == 'external' else YEARS, ('single_level','multi_level'),
                     ('weak_device','strong_device')):
            partition(g, sets, total, mode)
        partition(g, BINS[1:], g['novel'], mode)
        check(g['change']['final'] == scores['changes_joint'], mode + ': arrival')


def main():
    training(read('training.json'), read('inputs.json'))
    reports = {name:read(name+'.json')['modes'] for name in (*VIEWS, 'diagnostic', 'online')}
    for name, modes in reports.items():
        check(set(modes) == set(MODES), name + ': modes')
    original = reports['metrics']
    previous(original)
    floors(reports['online'])
    combined(reports)
    for mode, ref in original.items():
        for name in VIEWS:
            comparison(name, mode, reports[name][mode], ref, all_cuts=(name == 'metrics'))
        diagnostic(mode, reports['diagnostic'][mode], ref)
        r = reports['motion'][mode]
        online = reports['online'][mode]
        chosen = dict(research='target', phone='drift', external='turn')[mode]
        check(online['walks'] == r['walks'] and online['variant'] == chosen
              and 0 <= online['peak_m'] <= 1.e-5, mode + ': replay mismatch')
        for k in ('scores', 'motion'):
            check(online[k] == r[k][chosen] and r[k]['refresh'] == reports['bounds'][mode][k]['refresh'],
                  mode + ': stream or reference mismatch ' + k)
    print('Verified 311 training walks, 25 external surveys, 135 forecast prefixes, '
          '691 primary and 607 external markers, four paired reports, diagnostics and 127805 replayed ticks.')


if __name__ == '__main__':
    main()
