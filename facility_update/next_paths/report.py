"""Build the paired aggregate only from the stored summary. No predictions or maps."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
NAMES = dict(base='통과 확인과 방향 보정', slide='벽 접촉 처리', retrace='최근 4초 재검사', joint='두 방법 결합')


def combine(table, name):
    a, b = (table[name+'_'+m] for m in ('normal', 'elevator'))
    assert set(a) == set(b)
    return {k:a[k]+b[k] for k in a}


def tables(r):
    assert r['synthetic'] and not r['fieldVerified']
    s = r['scope']
    n = r['n']
    assert s['normal']+s['elevator'] == n and n*4 == r['checks']
    rows = []
    for key, label in NAMES.items():
        x = combine(r['totals'], key)
        stop = combine(r['stop'], key)
        assert x['walks'] == n == stop['cases']
        assert x['points'] == x['missed']+x['wrongXY']+x['wrongFloor']+x['both']+x['hit5']
        if not rows:
            ref, cab, ctrl = x['points'], x['noCabinReference'], x['hit5']
        else:
            assert (ref, cab) == (x['points'], x['noCabinReference'])
            d = combine(r['comparison'], key)
            assert x['hit5'] == ctrl+d['gained']-d['lost']
        assert stop['error']+stop['clearEnd'] <= n
        rows.append((label,x,stop))
    total = ref+cab
    print(f"{s['withCases']}개 역에서 첫 표본과 다른 일반 {s['normal']}건, 승강기 우선 {s['elevator']}건을 재생했다. "
          f"각 방법의 분모는 {total:,}시점이다. 승강기 안의 참조 누락 {cab:,}시점과 나머지 {ref:,}시점 중 미확정은 실패다.")
    def table(header, fn):
        print()
        print('| 방법 | '+header+' |')
        print('|---|'+'---:|'*(1+header.count('|')))
        for label, x, stop in rows:
            print('| '+label+' | '+' | '.join(v if isinstance(v,str) else f'{v:,}' for v in fn(x,stop))+' |')
    table('동층 3m | 동층 5m | 5m 적중률 | 미확정 | 수평만 오판 | 층만 오판 | 동시 오판',
          lambda x,_:[x['hit3'],x['hit5'],f"{x['hit5']/total:.2%}",x['missed'],x['wrongXY'],x['wrongFloor'],x['both']])
    table('개찰 적중 | 개찰 조기 | 개찰 오판 | 승강기 조기 | 최종 5m | 최종 위치와 시설 순서 | 이탈 | 복귀',
          lambda x,_:[x[k] for k in ('gate','gateEarly','gateWrong','rideEarly','end5','fullEnd','loss','back')])
    table('정지 동선 오판 | 마지막 미확정 | 오판 없이 상태 표시',
          lambda _,z:[z[k] for k in ('error','pending','clearEnd')])
    print(f"\n공통 입력 구간의 출력 일치 검사는 {r['checks']}건이다.")


if __name__ == '__main__':
    tables(json.loads((ROOT/'summary.json').read_text(encoding='utf8')))
