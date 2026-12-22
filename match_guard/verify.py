"""Standard-library offline audit of split counts and all paired comparisons."""
import json
from field16.verify import verify_table
from uah_trial.verify import check
from . import HERE, stamps
from .select import choose

NAMES = ('memory', 'fixed', 'adaptive', 'relative', 'double', 'double_guard',
         'transfer', 'cross', 'cross_guard')
LIVE = ('relative', 'double', 'double_guard', 'transfer', 'cross', 'cross_guard')


def read(name):
    return json.loads((HERE/(name+'.json')).read_text('utf8'))


def files(d):
    check(bool(d) and all((HERE/k).resolve().is_relative_to(HERE.parent) for k in d), 'Source path')
    check(stamps(' '.join(d)) == d, 'File revision changed')


def training(record):
    files(record['source'])
    files(record['inputs']['version'])
    counts = record['inputs']['counts']
    sites = record['sites']
    check(set(sites) == set(counts) == {'2018', '2019', '2020', '2022', '2025'}, 'Training years')
    check(sum(v['walks'] for v in counts.values()) == 311, 'Training logs')
    for year, row in sites.items():
        data = counts[year]
        check(row['logs'] == data['walks'] == data['markers']-data['post_launch'], 'Training clocks')
        check(row['queries'] == data['query'] and row['atlas'] == data['bank'], 'Profiles')
        check(0 < row['query_logs'] <= data['query_walks'] <= data['magnetic_walks'], 'Query count')
        check(0 < row['atlas_logs'] <= data['bank_walks'] <= data['magnetic_walks'], 'Atlas count')
        check(max(row['query_logs'], row['atlas_logs']) <= row['used_logs'] <=
              min(data['magnetic_walks'], row['query_logs']+row['atlas_logs']), 'Log count')
        check(0 <= row['near'] <= row['used'] == min(row['pairs'], 150000), 'Training pairs')
        check(record['width'] == row['width'] == 40, 'Feature dimension')
    for k, col in [('pairs', 'used'), ('near', 'near')]:
        check(record[k] == sum(r[col] for r in sites.values()), 'Total pairs')
    check(record['trees'] == 90 and len(bytes.fromhex(record['weight_sha256'])) == 32, 'Weights')


def relative_pairs(row, n):
    reference = row['scores']['memory']['pass5']
    for k, metrics in row['scores'].items():
        v = row['vs_memory'][k]
        a = v['all']
        check(a['n'] == n and a['before'] == reference and a['after'] == metrics['pass5'],
              'Changed magnetic comparison')
        check(all(v['near'][col]+v['far'][col] == num for col, num in a.items()), 'Coverage total')
        for tag, item in v.items():
            if tag != 'all':
                ref = row['coverage']['memory'][tag]
                check(item['before'] == ref['after'] and item['n'] == ref['n'], 'Coverage subset')
                target = row['coverage'][k][tag]['after'] if k != 'prior' else ref['before']
                check(item['after'] == target, 'Other policy coverage')
            check(0 <= item['gain'] <= item['n']-item['before'] and
                  0 <= item['loss'] <= item['before'] and
                  item['after'] == item['before']+item['gain']-item['loss'], 'Delta')


def verify():
    training(read('fit'))
    old = read('../field16/stability')
    control = read('../outage/transition')
    diagnosis = read('diagnosis')
    files(diagnosis['source'])
    outcomes = read('losses')
    files(outcomes['source'])
    choice = read('choice')
    files(choice['source'])
    for group, n, ticks in [('development', 314, 11023), ('regression', 210, 9438)]:
        doc = read(group)
        files(doc['source'])
        cells = diagnosis[group]['cells']
        check(sum(q['n'] for q in cells.values()) == n and all(
              0 <= q['good'] <= q['active'] <= q['n'] for q in cells.values()), 'Anchor count')
        if group == 'development':
            check(choose(doc['modes']) == choice['method'], 'Development rule')
            check('choice.json' not in doc['source'], 'Selection order')
        else:
            check('choice.json' in doc['source'], 'Missing decision')
        check(set(doc['modes']) == {'full', 'sparse', 'none', '0', '40', '80'}, 'Schedules')
        for mode, row in doc['modes'].items():
            verify_table(row, control[group][mode], n, ticks, NAMES)
            relative_pairs(row, n)
            check(row['scores']['memory'] == old[group][mode]['scores']['memory'], 'Control')
            check(row['coverage']['memory']['near']['n'] == cells['near']['n'], 'Coverage')
        for mode in ('full', 'sparse', 'none'):
            report = doc['modes'][mode]
            baseline = report['vs_memory'][choice['method']]['all']
            stats = outcomes[group][mode]
            for subset, s in stats.items():
                expected = n-baseline['after'] if subset == 'miss' else baseline[subset] if subset != 'all' else n
                check(s['n'] == expected == sum(s['route'].values()) == sum(s['phone'].values()),
                      'Diagnostic counts')
                check(s['any32_and_anchor']+s['any32_only'] == s['cross_any'] and
                      s['any32_and_anchor']+s['anchor_only'] == s['cross_anchor'] and
                      s['cross_any']+s['anchor_only']+s['neither'] == expected, 'Retrieval breakdown')
            for k in ('prior', 'memory', 'cross', 'double', 'transfer', 'cross_guard'):
                check(stats['all'][k] == report['scores'][k]['pass5'], 'Diagnostic policy')
        for method in doc['retrieval'].values():
            s = method['all']
            check(0 <= s['top'] <= s['any32'] <= s['active'] <= s['n'] == n, 'Retrieval')
    online = read('online')
    files(online['source'])
    check(online['ticks'] == 9438 and online['selected'] == choice['method'], 'Online run')
    verify_table(online['report'], control['regression']['full'], 210, 9438, LIVE)
    for k in LIVE:
        s = online['policies'][k]
        check(s['score_match'] and s['screen_match'] and s['over_mm'] == 0 and
              0 <= s['max_m'] <= .001, 'Live mismatch')
        for key in ('scores', 'screens'):
            check(online['report'][key][k] == doc['modes']['full'][key][k], 'Parity')
    print('Verified 5 training partitions, 6 schedules, grouped choice and 9,438 online ticks.')


if __name__ == '__main__':
    verify()
