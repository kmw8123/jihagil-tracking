"""Cross-check aggregate results without accessing devices, trajectories or weights."""
from field16.verify import sources, check
from uah_trial.verify import digest
from . import HERE, read, METHODS, CLOCKS, SITES


def verify_clock(table, seconds):
    total = table['all']
    check(total['seconds'] == seconds and total['records'] == 9, 'Changed denominator')
    check(set(table) == {'all', *SITES, 'silent_walks', 'active_walks'}, 'Missing group')
    for group, row in table.items():
        n = row['seconds']
        check(0 <= row['without_first'] <= row['over15'] <= n and
              0 <= row['scans'] <= n and n >= row['records'] > 0, 'Timing totals')
        scores = row['scores']
        baseline = scores['inertial']
        check(set(scores) == set(METHODS), 'Missing model')
        if group == 'silent_walks':
            check(row['scans'] == 0 and row['without_first'] == n and
                  all(v == baseline for v in scores.values()), 'Correction without signal')
        for method, score in scores.items():
            check(score['n'] == n and 0 <= score['median_m'] <= score['p90_m'] < float('inf'),
                  'Distribution')
            check(0 <= score['3']['pass_count'] <= score['5']['pass_count'] <= n, 'Radii')
            for r in ('3', '5'):
                old = baseline[r]['pass_count']
                a = score[r]
                check(a['pass_count'] == old + a['gain'] - a['loss'] and
                      0 <= a['loss'] <= old and 0 <= a['gain'] <= n-old and
                      abs(a['percent'] - 100*a['pass_count']/n) <= .000500001, 'Paired total')
                if method == 'inertial':
                    check(a['loss'] == a['gain'] == 0, 'Control differed from itself')
    for pairs in (SITES, ('active_walks', 'silent_walks')):
        for k in ('seconds', 'scans', 'records', 'over15', 'without_first'):
            check(total[k] == sum(table[g][k] for g in pairs), 'Group count '+k)
        for method in METHODS:
            for r in ('3', '5'):
                for k in ('pass_count', 'gain', 'loss'):
                    check(total['scores'][method][r][k] ==
                          sum(table[g]['scores'][method][r][k] for g in pairs), 'Group score '+k)


def verify_diagnostics(d, row, chosen):
    total, reception = d['all'], d['reception']
    check(total['n'] == row['seconds'] and total['pass5'] == row['scores'][chosen]['5']['pass_count']
          and reception['scans'] == row['scans'], 'Changed observations')
    check(0 <= reception['strongest'] <= reception['any_candidate'] <= reception['covered']
          <= row['scans'] and 0 <= reception['cluster'] <= row['scans'], 'Candidate counts')
    for parts in (('fresh', 'stale', 'unseen'), ('survey_near', 'survey_far')):
        for k in ('n', 'pass5', 'over20'):
            check(sum(d.get(g, {}).get(k, 0) for g in parts) == total[k], 'Diagnostic partition')
        for g in parts:
            if g in d:
                v = d[g]
                check(0 <= v['pass5'] <= v['n']-v['over20'] <= v['n'], 'Diagnostic range')


def verify():
    incoming = read('../niloc_source/training')
    check(set(incoming) == set(SITES) and sum(v['records'] for v in incoming.values()) == 44 and
          sum(v['reference_seconds_after_start'] for v in incoming.values()) == 25257, 'Input')
    lock = read('../niloc_motion/lock')
    # The first run stored exact Windows bytes. Accept either original newline convention.
    from hashlib import sha256
    for name, expected in lock['prerequisites']['sources'].items():
        path = (HERE.parent/'niloc_motion'/name).resolve()
        check(path.is_relative_to(HERE.parent) and path.is_file(), 'Invalid source')
        raw = path.read_bytes().replace(b'\r\n', b'\n')
        check(expected in {sha256(b).hexdigest() for b in (raw, raw.replace(b'\n', b'\r\n'))},
              'First run source '+name)
    check(read('../niloc_motion/internal')['frozen_sha256'] ==
          digest(HERE.parent/'niloc_motion'/'lock.json') and lock['selected'] == 'trees', 'First run')
    split, fit, dev, test, diag = docs = [read(k) for k in
                                         ('split','fit','selection','internal','diagnostic')]
    for doc in docs:
        sources(doc, HERE)
    check(split['removed'] == 2 and split['counts'] == dict(fit=24, selection=9, internal=9)
          and split['shared'] == [dict(part='selection', same_samples=0, seconds=0.0),
                                  dict(part='internal', same_samples=4698, seconds=23.485)],
          'Source overlap')
    check(fit['records'] == 24 and fit['seconds'] == 14798 and
          [fit['maps'][s]['points'] for s in SITES] == [1791, 1270] and
          sum(m['usable'] for m in fit['maps'].values()) == 21, 'Model training')
    def rank(method):
        x = [dev['clocks'][k]['all']['scores'][method] for k in CLOCKS]
        return (sum(i['5']['pass_count'] for i in x), sum(i['3']['pass_count'] for i in x),
                -sum(i['p90_m'] for i in x))
    chosen = max(METHODS, key=rank)
    check(chosen == dev['method'] == test['method'] == 'corrected' and
          'selection.json' in test['source'] and 'internal.json' in diag['source'], 'Selection')
    for part, doc, n in [('selection', dev, 5605), ('internal', test, 3978)]:
        check(doc['prefix'] == 9 and set(doc['clocks']) == set(CLOCKS), 'Prefix checks')
        delay = doc['clocks']['delay']
        for table in doc['clocks'].values():
            verify_clock(table, n)
            for key in ('all', *SITES):
                check(table[key]['scores']['inertial'] == delay[key]['scores']['inertial'],
                      'Different inertial baseline')
        for s in SITES:
            verify_diagnostics(diag['tables'][part][s], delay[s], chosen)
    print('Verified sources, exclusions, 24/9/9 split, 3 clocks, 6 methods and error partitions.')


if __name__ == '__main__':
    verify()
