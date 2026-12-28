import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
names=dict(joint='기존',lift='승강기 복구',checkpoint='8초 보존',height='높이 보류',both='높이·충돌 보류',guarded='개찰선 오차 확인')


def combine(table,k):
    a,b=(table[k+'_'+j] for j in ('normal','elevator'))
    return {f:a[f]+b[f] for f in a}


def tables(r):
    rows=[]
    for k in r['time']:
        v=combine(r['totals'],k)
        z=combine(r['stop'],k)
        e=combine(r['empty'],k)
        assert v['walks']==z['cases']==r['n']
        assert v['points']==v['hit5']+v['wrongXY']+v['wrongFloor']+v['both']+v['missed']
        if k=='joint':
            n=v['points'];m=v['noCabinReference']
        else:
            assert (n,m)==(v['points'],v['noCabinReference'])
        rows.append((names[k],v,z,e['dead']))
    print(f"{r['stations']}개 역의 합성 동선 {r['n']}건을 비교했다. 분모는 {n+m:,}시점이다. 승강기 중간 참조 누락 {m:,}개와 나머지 {n:,}시점 중 미확정은 실패다. 개찰 직전까지의 같은 입력에 대해 출력 일치를 {r['checks']}회 확인했다.")
    def table(head,get):
        print()
        print('| 방식 | '+head+' |')
        print('|---|'+'---:|'*(1+head.count('|')))
        for label,v,z,dead in rows:
            print('| '+label+' | '+' | '.join(x if isinstance(x,str) else f'{x:,}' for x in get(v,z,dead))+' |')
    table('동층 3m | 동층 5m | 5m 비율 | 미확정 | 수평만 오판 | 층만 오판 | 동시 오판',lambda v,z,d:
          [v['hit3'],v['hit5'],f"{v['hit5']/(n+m):.2%}",v['missed'],v['wrongXY'],v['wrongFloor'],v['both']])
    table('개찰 적중 | 개찰 조기 | 승강기 조기 | 승강기 순서 | 최종 5m | 최종 위치와 시설 순서 | 후보 소진',lambda v,z,d:
          [v['gate'],v['gateEarly'],v['rideEarly'],f"{v['ordered']}/{v['orderedDenom']}",v['end5'],v['fullEnd'],d])
    table('이탈 | 복귀 | 정지 반례 오판 | 정지 후 미확정 | 정지 오판 없이 표시',lambda v,z,d:
          [v['loss'],v['back'],z['error'],z['pending'],z['clearEnd']])


if __name__=='__main__':
    for where in ['checkpoint/summary','short_gap/summary','fare_uncertainty/regression','fare_uncertainty/third']:
        p=ROOT/(where+'.json')
        if p.exists():
            print(where)
            tables(json.loads(p.read_text('utf8')))
