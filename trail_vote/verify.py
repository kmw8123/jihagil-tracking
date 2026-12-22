"""Check aggregate results with Python's standard library alone."""
from field16.verify import verify_table
from uah_trial.verify import check
from . import stamps
from .policy import read, choose

MODES = {'full', 'sparse', 'none', '0', '40', '80'}
NAMES = {'memory', 'cross_guard', 'instant', 'history', 'ranked', 'parallel', 'temporal',
         'carry', 'rescue', 'deferred'}


def files(doc):
    src = doc['source']
    check(bool(src) and src == stamps(' '.join(src)), 'Version mismatch')


def carry():
    data = read('../carry_field/results')
    for name, sha in data['code'].items():
        k = '../carry_field/'+name
        check(stamps(k)[k] == sha, 'Carry source')
    for year, n, logs in [('WU', 4194, 26), ('OxIOD', 12967, 15)]:
        s = data[year]['scores']
        check(sum(f['query_logs'] for f in data[year]['folds']) == logs, 'Hold-out logs')
        for k, count in [('logs', logs), ('ticks', n)]:
            check(s['all'][k] == count == s['pocket'][k]+s['hand'][k], 'Placement totals')
        for row in s.values():
            for key in ('field', 'magnitude', 'center'):
                item = row[key]
                rates = [item[f'within_{m}m_pct'] for m in (1, 2, 3, 5)]
                check(sorted(rates) == rates and 0 <= rates[0] <= rates[-1] <= 100., 'Radii')
                check(item['missing'] == 0 and item['median_m'] >= 0., 'Availability')
            check(row['center']['within_5m_pct'] == 100., 'Stationary baseline')


def train():
    info = read('fit')
    files(info)
    check((info['width'], info['trees'], info['rows']) == (28, 80, 70612), 'Fit dimensions')
    check(sum(s['pairs'] for s in info['sites'].values()) == info['rows'], 'Training pairs')
    check(len(bytes.fromhex(info['weight_sha256'])) == 32, 'Local weights')
    scope = read('scope')
    files(scope)
    check(set(info['sites']) == set(scope['sites']) == {'2018', '2019', '2020', '2022', '2025'},
          'Training sites')
    for k, s in info['sites'].items():
        r = scope['sites'][k]
        check(s['queries'] == r['queries'] and s['active'] <= s['queries'] and
              s['strong'] == r['strong'] and s['good'] == r['good'], 'Held-year counts')
        check(0 <= s['ranked'] <= s['any4'] <= s['active'] and
              0 <= s['first'] <= s['any4'] and s['within'] <= s['pairs'], 'Ranking')
        check(s['good'] <= r['any4'] <= r['strong'] <= s['active'] and
              0 <= r['strong_near'] <= min(r['strong'], r['near']), 'High scores')


def delta(a, old, new, n):
    check(a['n'] == n and a['before'] == old and a['after'] == new and
          old+a['gain']-a['loss'] == new and 0 <= a['loss'] <= old and
          0 <= a['gain'] <= n-old, 'Paired counts')


def changes(doc, results, chosen, n):
    for m in ('full', 'sparse', 'none'):
        stats = doc[m]
        comp = results[m]['vs_cross'][chosen]['all']
        prev = results[m]['vs_memory']['cross_guard']
        check(stats['all']['n'] == n and stats['gained']['n'] == comp['gain']
              and stats['lost']['n'] == comp['loss'], 'Transition totals')
        check(stats['previous_loss']['n'] == prev['loss'] and stats['previous_gain']['n'] == prev['gain'],
              'Prior losses')
        check(stats['all']['chosen'] == comp['after'] == n-stats['failed']['n'] and
              stats['failed']['chosen'] == 0, 'Failure groups')
        for mask in stats.values():
            check(all(0 <= c <= mask['n'] for c in mask.values()), 'Mask bounds')
            check(max(mask[k] for k in ('instant', 'ranked', 'temporal')) <= mask['any']
                  <= mask['same'], 'Candidate groups')


def verify():
    train()
    carry()
    before, choice = read('selection_before_fix'), read('choice')
    files(choice)
    chosen = choice['method']
    check(chosen == before['method'] == choose(read('development')['modes'])
          and choice['source']['policy.py'] == before['source']['policy.py'], 'Selection')
    controls = read('../outage/transition')
    extra = read('breakdown')
    files(extra)
    for group, n, ticks in [('development', 314, 11023), ('regression', 210, 9438)]:
        doc = read(group)
        files(doc)
        check(('choice.json' in doc['source']) == (group == 'regression'), 'Decision order')
        old = read('../match_guard/'+group)['modes']
        tables = doc['modes']
        check(set(tables) == MODES, 'Incomplete radio masks')
        for m, r in tables.items():
            verify_table(r, controls[group][m], n, ticks, NAMES)
            for b in ('cross_guard', 'memory'):
                check(r['scores'][b] == old[m]['scores'][b] and r['screens'][b] == old[m]['screens'][b],
                      'Changed control')
                p = r['scores'][b]['pass5']
                for k, s in r['scores'].items():
                    if k != b:
                        a = r['vs_cross'][k]['all'] if b == 'cross_guard' else r['vs_memory'][k]
                        delta(a, p, s['pass5'], n)
        changes(extra[group], tables, chosen, n)
    live = read('online')
    files(live)
    check(live['method'] == chosen and set(live['modes']) == {'full', 'none'}, 'Live methods')
    for m, stats in live['modes'].items():
        check(set(stats) == NAMES, 'Live methods')
        for k, s in stats.items():
            check(0 <= s['max_m'] <= .001 and s['over_mm'] == 0 and
                  all(s[key] == tables[m][key][k] for key in ('screens', 'scores')), 'Live display')
    print('Verified five site exclusions, six masks, 18,876 live updates and 41 carry recordings.')


if __name__ == '__main__':
    verify()
