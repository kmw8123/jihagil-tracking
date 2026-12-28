"""Build a short aggregate report without accessing raw positions or sensor identities."""
from .source import HERE,EVAL
from .run import read,ARMS

def build():
    data=read(HERE/'report.json')
    rows=data['scores']
    signals=read(HERE/'sealed.json')['ticks_with_static_signals']
    titles=('고정속도','학습 속도','학습 속도 + 평면도','고정속도 + 평면도·설비','학습 속도 + 평면도·설비')
    def ratio(r,k='hit5'):
        return f"{r[k]}/{r['points']} ({r[k]*100/r['points']:.2f}%)"
    lines=['# 건물을 분리한 보행 추적 평가','',
       '학습 3개 건물 183건, 검증 1개 건물 9건, 재평가 3개 건물 9건이다. 2017년 3개 건물은 이번 학습과 검증에서 제외했다. 이미 본 개발 자료로 기존 74.46% 실험과 현지 지도 조건이 다르다. [원인과 조건](README.md) · [전체 집계](report.json) · [고정한 모델](fit.json)','',
       '## 동일 층 및 수평 5m 이내','',
       '| 조건 | CAR | UJITI | UJIUB | 지점 합산 | 건물별 평균 |',
       '|---|---:|---:|---:|---:|---:|']
    for arm,title in zip(ARMS,titles):
        g=rows[arm]
        lines.append('| '+' | '.join([title]+[ratio(g[k]) for k in (*EVAL,'all')]+[f"{g['macro_pct5']:.2f}%"])+' |')
    lines+=['','## 주 평가 조건의 오차 분해','',
            '| 건물 | 3m | 층 일치 | 전환 직후 5m | 수평만 실패 | 층만 실패 | 둘 다 실패 | 누락 | 고정 신호 수신 갱신 |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for s in (*EVAL,'all'):
        r=rows['learned_static'][s]
        t=(str(r['transition5'])+'/'+str(r['transition'])) if r['transition'] else '해당 없음'
        tick=signals[s] if s in signals else sum(signals.values())
        lines.append('| '+' | '.join([s,ratio(r,'hit3'),ratio(r,'floor'),t]+
                     [str(r[k]) for k in ('xy_only','floor_only','both','missing')]+[str(tick)])+' |')
    lines+=['','## 같은 지도 조건의 보행별 대조','']
    for arm in ['learned','learned_static']:
        v=rows[arm];p=v['paired']
        diff=100*(v['all']['hit5']-rows[p['baseline']]['all']['hit5'])/607
        name='도면·고정 설비 사용' if arm=='learned_static' else '센서만 사용'
        lines.append(f"- {name} 시 학습 속도의 변화는 {diff:+.2f}%p다. 고정속도에 비해 {p['gain']}개 지점을 회복하고 {p['loss']}개를 잃었다. 보행 {p['walks_up']}건은 개선되고 {p['walks_down']}건은 악화됐다.")
    a,b,c=(data['min_distance_km'][k] for k in ('train_validation','train_target','validation_target'))
    lines+=['',f'실측 지점 간 최소 직선거리는 학습–검증 {a:.2f}km, 학습–재평가 {b:.2f}km, 검증–재평가 {c:.2f}km였다. 세 그룹 사이에 전체 가속도 배열이 정확히 일치하는 기록은 없었다. 기기나 사람까지 다르다는 의미는 아니다.','',
            '고정 신호 갱신은 매 반초까지 새 표본이 들어왔고 등록된 설비와 일치하며 강도 기준을 통과한 횟수다. 실제 보정에 쓰려면 층까지 일치해야 한다. 9건은 9개의 서로 독립적인 동선이 아니므로 지점 수만으로 신뢰구간을 계산하지 않았다.','']
    text='\n'.join(lines)
    target=HERE/'RESULTS.md'
    if target.exists():assert target.read_text('utf8')==text
    else:target.write_text(text,encoding='utf8')
    print(text)
if __name__=='__main__':build()
