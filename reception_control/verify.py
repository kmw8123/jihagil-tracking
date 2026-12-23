"""Check published counts and source hashes offline, with no sensor access."""
from collections import Counter
from field16.verify import sources
from . import CASES, SITES, check, read, version
from . import HERE


def check_motion(q):
    check(all(type(a) is int and 0 <= a <= q['ticks'] for a in q.values()), 'Invalid counts')
    check(q['different'] == sum(q[k] for k in ('stride_only', 'heading_only', 'both', 'accumulated')),
          'Motion partition')
    check(q['held_zero'] <= q['heading'] <= q['take'] and
          q['heading_only'] + q['both'] <= q['heading'] and
          q['stride_only'] + q['both'] <= q['stride'] and
          q['different'] + q['cancelled'] <= q['ticks'], 'Impossible motion counts')


def check_group(q):
    scores = q['scores']
    check(1 <= q['routes'] <= q['walks'] and set(scores) == {*CASES,'original'}, 'Walk or model set')
    n = scores['none']['references']
    for k, a in scores.items():
        f = a['floor_count']
        check(a['references'] == n and 0 <= a['pass3'] <= a['pass5'] == a['joint'] <= f <= n
              and a['pass5'] + a['wrong_xy_only'] == f and a['missing'] == a['no_fix'] == 0
              and f + a['wrong_floor_only'] + a['wrong_both'] == n and
              0 <= a['change_pass3'] <= a['changes_joint'] <= a['change_floor'] <= a['level_changes']
              and 0 <= a['median_m'] <= a['p90_m'], 'Inconsistent score')
        for metric, key in [('pass3','joint_3m_pct'), ('pass5','joint_pct'), ('floor_count','floor_pct')]:
            check(abs(a[metric] * 100 / n - a[key]) <= .005001, 'Inconsistent percentage')
        if k != 'original':
            for key in ('floor_count', 'change_floor', 'level_changes'):
                check(a[key] == scores['none'][key], 'Floor or denominator changed')
    check(set(q['paired']) == {'none_to_wifi','none_to_ble','none_to_full','wifi_to_full','ble_to_full'},
          'Incomplete paired comparisons')
    for name, pair in q['paired'].items():
        left, right = name.split('_to_')
        for radius in ('3', '5'):
            a, b = (scores[k]['pass' + radius] for k in (left, right))
            p = pair[radius]
            lo, hi = p['resample_pp']
            check(0 <= p['loss'] <= a <= n-p['gain'] and 0 <= p['gain']
                  and p['gain']-p['loss'] == b-a and -100 <= lo <= hi <= 100
                  and abs((b-a)*100/n - p['delta_pp']) <= .000051
                  and p['better_routes'] + p['worse_routes'] <= q['routes'], 'Paired difference')


def check_registered(report, dual):
    sources(dual, HERE)
    check(set(report['source']) | {'REGISTERED.md', 'registered.py', '../slot_signal/export.py',
          '../slot_signal/training.json','../slot_signal/realtime.py','../slot_signal/orbit_eval.py',
          '../slot_signal/features.py'} == set(dual['source']), 'Unpinned registered inputs')
    clocks = dual['registered_ticks']
    q = clocks['all']
    check(sum((Counter(clocks[k]) for k in SITES), Counter()) == Counter(q) and q['none'] == 0
          and 0 < q['ble'] <= q['full'] <= 56533 and 0 < q['wifi'] <= q['full']
          and all(2 <= clocks[k]['prefixes'] <= 4 for k in SITES), 'Dual receiver coverage')
    groups = dual['groups']
    check(set(groups) == {'all', *SITES, 'ble_present', 'ble_absent'}, 'Missing group')
    for key, group in groups.items():
        base = report['groups'][key]
        check(group['walks'] == base['walks'] and group['routes'] == base['routes']
              and group['scores']['none'] == base['scores']['none'], 'Changed control')
        check(set(group['scores']) == set(CASES), 'Missing registered score')
        check(set(group['paired']) == {'ble','wifi','full','wifi_to_full'}, 'Unpaired registered score')
        for mode, score in group['scores'].items():
            prior = base['scores'][mode]
            for stat in ('references','floor_count','level_changes','change_floor'):
                check(score[stat] == prior[stat], 'Changed denominator or floor')
            check(0 <= score['pass3'] <= score['pass5'] == score['joint'] <= score['floor_count']
                  and score['floor_count'] == score['pass5'] + score['wrong_xy_only']
                  and score['wrong_floor_only'] + score['wrong_both'] + score['floor_count'] ==
                      score['references'] and score['missing'] == 0, 'Registered score')
            if key in ('2018','2019','2020'):
                check(score == prior, 'Changed classifier at non-BLE site')
        for comp, item in group['paired'].items():
            first, second = ('wifi','full') if comp=='wifi_to_full' else ('none',comp)
            for radius in ('3','5'):
                a,b = [group['scores'][k]['pass' + radius] for k in (first, second)]
                p = item[radius]
                n = group['scores']['none']['references']
                check(0 <= p['loss'] <= a <= n - p['gain'] and p['gain'] >= 0
                      and p['gain'] - p['loss'] == b - a and
                      abs(p['delta_pp'] - (b-a)*100/n) <= .000051, 'Paired registered scores')
    for split in (SITES, ('ble_present','ble_absent')):
        for key in CASES:
            for stat in ('references','pass3','pass5','changes_joint','floor_count'):
                check(sum(groups[k]['scores'][key][stat] for k in split) == groups['all']['scores'][key][stat],
                      'Registered site total')


def verify(report=None):
    if report is None:
        report = read('metrics')
    check(report['source'] == version(), 'Source changed')
    previous = read('../radio_budget/validation')
    motion = report['motion']
    old = read('../segment_motion/comparison')['counts']
    for row in motion.values():
        check_motion(row)
    m = motion['all']
    check(m['ticks'] == old['ticks'] == 56533 and m['walks'] == old['walks'] == 63
          and m['different'] == old['vector_different'] == 2947
          and m['take'] == previous['reception']['all']['prior']['gyro'] == 833, 'Changed movements')
    groups = report['groups']
    check(set(groups) == {'all', *SITES, 'pressure', 'absent', 'ble_present', 'ble_absent'},
          'Incomplete groups')
    check(groups['all']['routes'] == 25 and groups['all']['walks'] == 63 and
          groups['pressure']['walks'] == 51 and groups['all']['scores']['none']['references'] == 691,
          'Coverage')
    for key, q in groups.items():
        check_group(q)
        if key in SITES or key == 'all':
            for scenario, ref in [('original','prior'), ('none','none')]:
                for stat in ('pass5', 'pass3', 'floor_count', 'changes_joint', 'references'):
                    check(q['scores'][scenario][stat] == previous['scores'][key][ref][stat],
                          'Unmatched prior')
    for parts in (SITES, ('pressure','absent'), ('ble_present','ble_absent')):
        if parts[0] in motion:
            check(sum((Counter(motion[k]) for k in parts), Counter()) == Counter(m), 'Motion totals')
        check(sum(groups[key]['walks'] for key in parts) == 63, 'Walk coverage')
        for mode in ('original', *CASES):
            for stat in ('references','pass3','pass5','floor_count','level_changes','changes_joint'):
                check(sum(groups[key]['scores'][mode][stat] for key in parts) ==
                      groups['all']['scores'][mode][stat], 'Site totals')
    empty = groups['ble_absent']['scores']
    check(empty['none'] == empty['ble'] and empty['wifi'] == empty['full'], 'BLE absent control')
    packets = report['reception']
    full = previous['reception']['all']['prior']
    for key in CASES:
        item = packets[key]
        check(item['ticks'] == m['ticks'] and item['wifi_callbacks'] ==
              (full['wifi_callbacks'] if key in ('wifi','full') else 0) and item['ble_packets'] ==
              (full['ble_packets'] if key in ('ble','full') else 0), 'Receiver mask')
    check(packets['none']['registered'] == packets['none']['current_radio'] == 0, 'Radio leak')
    check(all(full[k] == v for k, v in packets['full'].items()), 'Changed full observations')
    check_registered(report, read('registered'))


if __name__ == '__main__':
    verify()
    print('Verified fixed-motion receiver comparison.')
