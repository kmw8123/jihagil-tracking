"""Reconcile the frozen December ledger against app definitions and current diagnostics."""
import argparse
import collections
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEYS = 'exit line platform next mode trains'.split()
NAMES = dict(both='양쪽 단절', entry='개찰 전', platform='개찰 후', separate='개찰선 불일치',
             potential='연결 후보', service='운행 확인', fixed='앱 연결')


def read(p):
    return json.loads(p.read_text('utf-8-sig'))


def ledger(obj):
    result = {}
    for sid, m in obj['pending'].items():
        for ix, r in enumerate(m['items']):
            key = (sid, *(r[k] for k in KEYS))
            if key in result:
                raise ValueError(key)
            result[key] = (m['name'], ix, r)
    return result


def evaluate(app, raw):
    folder = app / 'artifacts/line1'
    base = ledger(read(folder / 'dec24/baseline.json'))
    now = ledger(read(folder / 'connections/pending.json'))
    assert len(base) == 449 and set(now) <= set(base)
    engine = read(folder / 'expansion/engine.json')
    menu = read(app / 'src/data/expansion.json')
    groups = [json.loads(s) for s in raw.read_text('utf-8-sig').splitlines() if s.strip()]
    probe = {(q['id'], r['ix']): r for q in groups for r in q['rows']}
    assert len(probe) == len(now) == sum(len(q['rows']) for q in groups)
    rows = []
    for key, (name, _, rec) in base.items():
        sid, exit_, line, platform, dest, mode, trains = key
        assert mode == '승강기 우선'
        row = dict(station=sid, name=name, **dict(zip(KEYS, key[1:])))
        if key in now:
            z = probe[sid, now[key][1]]
            row.update(reason=z['reason'], inside=z['behind'], outside=z['before'],
                       compatible=z['common'], replay=bool(z['hit']), alternative=bool(z['resumable']))
        else:
            assert trains == '일반'
            found = [r for r in menu[sid] if r['exit'] == exit_ and r['lineName'] == line
                     and r['next'] == dest and r['mode'] == 'elevator' and r['service'] == 'local'
                     and (platform == '미확인' or r['platform'] == platform)
                     and not r.get('startLabel')]
            assert len(found) == 1, (key, found)
            route = found[0]['id']
            r, = [r for r in engine[sid]['rows'] if r['id'] == route]
            assert r['paid'] == 1 and r['ok'] and r['rides'] and r['replanned'] and not r['openSurface']
            assert max(r['ms'], r['replanMs']) < 5000 and r['maxRise'] <= .06501
            row.update(reason='fixed', route=route, rides=r['rides'])
        rows.append(row)
    return rows


def report(rows):
    by = collections.defaultdict(collections.Counter)
    for r in rows:
        by[r['name']][r['reason']] += 1
        by[r['name']]['replay'] += int(r.get('replay', False))
    total = sum(by.values(), collections.Counter())
    lines = ['# 승강기 우선 경로 점검', '',
             '기존 449건을 출구·노선·방면·승차면·열차·이동 방식으로 대조했다. 보행 조합과 운행 조건이 섞인 원장이라 역 전체 구현율의 분모로 쓰지 않는다.',
             '', '| 역 | ' + ' | '.join(NAMES.values()) + ' | 후보 중 재생 성공 |',
             '|---|' + '---:|' * (len(NAMES)+1)]
    for station, counts in [*sorted(by.items()), ('계', total)]:
        lines.append('| '+station+' | '+' | '.join(str(counts[k]) for k in [*NAMES, 'replay'])+' |')
    lines.extend(['', '개찰 전은 출구에서 이용 가능한 개찰선에 도달할 수 없는 경우다. 개찰 후는 통과 뒤 승차면에 닿지 못한다. 양쪽에서 각기 다른 개찰선만 닿으면 불일치다. 승강기는 양방향으로 보고 층별 탐색 높이 제한을 풀어도 단절되는 곳부터 나눴다. 실제 역 설비 유무를 판정하지 않는다.',
                  '', '연결 후보는 계단이나 운행 중지, 턱·주차장과의 경계 등 검토가 남아 있다. 재생 성공은 기존 승강기 앞 동선을 번호 출구 지점에서 다시 실행해 본 부분집합이다. 오직 앱 연결 열만 이번에 반영됐다. [조건별 진단](rows.json)'])
    return '\n'.join(lines)+'\n'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('app', type=Path)
    p.add_argument('probe', type=Path)
    p.add_argument('--write', action='store_true')
    a = p.parse_args()
    results = evaluate(a.app, a.probe)
    for name, data in [('rows.json',json.dumps(results, ensure_ascii=False, separators=(',',':'))+'\n'),
                       ('STATUS.md',report(results))]:
        dest = HERE / name
        if a.write:
            dest.write_text(data, encoding='utf8', newline='\n')
        else:
            assert dest.read_text('utf8') == data
        print(name, hashlib.sha256(data.encode()).hexdigest()[:12])


if __name__ == '__main__':
    main()
