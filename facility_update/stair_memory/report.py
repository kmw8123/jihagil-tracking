"""Build station and perturbation comparisons from phone-free app replays."""
from pathlib import Path
import json
HERE=Path(__file__).parent
def load(k):
    return json.loads((HERE/(k+'.json')).read_text(encoding='utf8'))

def rows(records,arm):
    group=[r[arm] for r in records]
    def total(key):return sum(r[key] for r in group)
    n=total('points')
    err=sum(total(k) for k in ('absent','missed','wrongFloor','wrongXY','both'))
    assert err+total('hit5')==n
    failures=[sum(r['turn'][k] for r in group) for k in ('lastHit','unconfirmed','falseEvent','wrongFloor')]
    peak=max(r['motion']['peak'] for r in group)
    jumps=sum(r['motion']['over1_5'] for r in group)
    cf=max(r['maxCorrection'] for r in group)
    return [total('hit3'),total('hit5'),n,f"{total('hit5')/n:.2%}",total('missed'),total('absent'),
            total('wrongXY'),total('wrongFloor'),total('both'),total('rescues'),
            str(total('correct5s'))+'/'+str(total('vertical')),total('unmatched'),
            total('gateEarly'),total('end5'),total('all'),*failures,cf,peak,jumps]

def table():
    print('| 교란 | 역 | 방식 | 3m | 5m | 시점 | 5m 비율 | 보류 | 중간 기준 없음 | 수평 | 층 | 둘 다 | 복구 작동 | 5초 이내 | 미대응 알림 | 개찰 조기 | 최종 5m | 도착 및 순서 | 회차 성공 | 회차 미확정 | 회차 오알림 | 회차 오층 | 최대 보정m | 최대 표시 변위m | 1.5m 초과 |')
    print('|'+'---|'*25)
    for key,name in [('summary','첫 번째'),('fresh','두 번째')]:
        data=load(key)
        assert data['synthetic'] and not data['fieldVerified']
        group=data['sets']
        for label,seq in [('동대문역사문화공원',group['ddp']),('왕십리',group['wangsimni']),('합계',sum(group.values(),[]))]:
            for arm,mode in [('projected','기준'),('recovered','보정')]:
                print('| '+' | '.join(map(str,[name,label,mode,*rows(seq,arm)]))+' |')
    print()
    for key in ['summary','fresh']:
        seq=sum(load(key)['sets'].values(),[])
        gain=sum(r['delta']['gained'] for r in seq)
        loss=sum(r['delta']['lost'] for r in seq)
        assert gain-loss==sum(r['recovered']['hit5']-r['projected']['hit5'] for r in seq)
        use=sum(r['recovered']['rescues']>0 for r in seq)
        print(f"- {key}의 동층 5m 이득 {gain}건, 손실 {loss}건. 복구를 사용한 동선 {use}/{len(seq)}건.")

if __name__=='__main__':table()
