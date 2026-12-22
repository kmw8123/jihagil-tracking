"""Offline arithmetic and integrity checks. No sensors or model libraries required."""
from pathlib import Path
from hashlib import sha256
import json


HERE = Path(__file__).resolve().parents[1]


def check(ok):
    if not ok:
        raise ValueError('Unexpected score or artifact')


def digest(p):
    return sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def verify(r):
    n = r['scores']['after']['references']
    check(0 <= r['walks'] <= n)
    for k in ('before', 'after', 'start'):
        s = r['scores'][k]
        check(s['references'] == n)
        check(0 <= s['pass3'] <= s['pass5'] == s['joint'] <= n)
        check(s['wrong_xy_only'] + s['joint'] == s['floor_count'])
        check(s['wrong_floor_only'] + s['joint'] == s['xy_count'])
        check(s['floor_count'] + s['wrong_floor_only'] + s['wrong_both'] + s['missing'] == n)
        check(0 <= s['changes_joint'] <= s['first_floor'] <= s['level_changes'] <= n)
        check(s['first_floor'] <= s['floor_count'])
        for m, h in [('joint_pct','pass5'), ('joint_3m_pct','pass3'), ('floor_pct','floor_count'),
                     ('horizontal_5m_pct','xy_count')]:
            check((n == 0 and s[m] is None) or (n and abs(100*s[h]/n - s[m]) <= .005001))
    for rad in ('3','5'):
        p = r['paired'][rad]
        check(p['gain'] - p['loss'] ==
              r['scores']['after']['pass'+rad] - r['scores']['before']['pass'+rad])
        check(p['better_walks']+p['worse_walks']+p['equal_walks'] == r['walks'])
    if 'groups' in r:
        g = r['groups']
        for sub in g.values():
            verify(sub)
        for left, right in [('pressure','no_pressure'), ('weak_device','strong_device'),
                            ('gap30','recent30'), ('multi_level','single_level')]:
            for key in ('references', 'pass3', 'pass5', 'floor_count', 'missing'):
                check(sum(g[x]['scores']['after'][key] for x in (left, right)) ==
                      r['scores']['after'][key])
        check(g['change']['scores']['after']['pass5'] == r['scores']['after']['changes_joint'])


def main():
    lock = json.loads((HERE/'protocol.json').read_text('utf8'))
    for path, want in lock['code'].items():
        check(digest(HERE.parent/path) == want)
    doc = json.loads((HERE/'scores.json').read_text('utf8'))
    check(digest(HERE/'protocol.json') == doc['protocol'])
    r = doc['results']
    check(r['external']['walks'] == 7)
    for name in ('research','phone','no_seoul','seoul_effect'):
        check(r[name]['walks'] == 1)
        check(r[name]['scores']['start'] == r['research']['scores']['start'])
    for v in r.values():
        verify(v)
    for mode, source in [('before','no_seoul'), ('after','research')]:
        check(r['seoul_effect']['scores'][mode] == r[source]['scores']['after'])
    print('Checked registered code, score arithmetic, source pairing and all strata.')


if __name__ == '__main__':
    main()
