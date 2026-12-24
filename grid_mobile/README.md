# 층별 신호 격자에서 실시간 위치 후보를 고르는 단계

## 구현과 범위

`JointGrid.rank`는 현재 층에 대해 계산해 둔 지자기·Wi-Fi·BLE 점수 행렬을 받아 한 시점에 최대 8개 후보를 고른다. 각 후보에 대해 특징 31개를 만들고 학습된 회귀 트리 100개의 출력을 더한다. 마지막으로 점수를 0~1로 제한한 뒤 `temporal_input`의 16시점 모델에 전달할 수 있는 형태로 반환한다. 좌표 단위는 현장 로컬 미터다.

- 학습에 쓴 자료는 기존 `route_transfer.train`의 joint 후보 182,534쌍이다. 같은 원본에서 만든 교차 검증 예가 포함되어 있어 독립 보행 건수로 해석할 수 없다. 모델은 후보가 정답에 가까울 때 점수가 높아지도록 학습했다. 출력은 보정된 정답 확률이 아니다.
- `export.py`는 원본 학습 산출물의 지문을 확인하고 회귀 상수, 숫자 분기, 자식 인덱스와 리프값만 81,752바이트의 `joint.json`에 담았다. 관측 원본이나 기지국·단말기 식별자는 포함하지 않는다.
- 이식 범위는 `route_transfer.field.shortlist`와 `route_transfer.infer.rank`의 joint 점수 계산이다. 선행 단계인 센서 수신, 보행 변위 및 층 추정, 훈련 격자 작성, `field.profile`과 `field.stack`의 과거 12초 관측 정렬·유사도 합산은 여전히 Python에 있다. 무선 제외 전용 motion 모델과 기기 앱 연결은 이 작업의 범위 밖이다.

## 호출 방법

```js
import {JointGrid} from './grid_mobile/grid.mjs'
import {TemporalGrid} from './temporal_input/stream.mjs'
import {TimeModel} from './temporal_live/live.mjs'

const ranker = new JointGrid(jointDocument)
const tracker = new TemporalGrid(new TimeModel(timeDocument))

function step(tick, base, delta, reference, bank, mats, aux) {
  const frame = {tick, base, delta, reference}
  if (tick % 2 === 0) frame.grid = ranker.rank(tick, bank, mats, aux)
  return tracker.step(frame)
}
```

모델 문서는 각각 `grid_mobile/joint.json`과 `temporal_vote/time.json`의 파싱 결과다. 0부터 매 0.5초마다 `step`을 호출하고 짝수 틱에서만 새 격자를 넣는다. `rank`는 과거 행렬을 보관하지 않으며 연속 시계와 층 전환 처리는 `TemporalGrid`가 담당한다.

| 입력 | 순서와 규칙 |
| --- | --- |
| bank | 현재 층에서 조사한 각 셀의 [x, y, 조사 건수, 지자기 유효 여부 0 또는 1]을 원래 셀 순서대로 이어 붙인 1차원 숫자 배열. 좌표는 1.5m 격자 기준 |
| mats | 같은 순서의 셀별 배열 8개. 종합점수, 지자기 누적, 무선 누적, 관측 지지량, 최근 4시점 점수합, 그 이전 점수합, 현재 지자기, 현재 무선 |
| aux | 최근 구간의 시점 수, 유효 관측 시점 수, 이동 거리, 무선 관측 시점 수, 현재 무선 수신 여부 0 또는 1 |
| 출력 | `{tick, candidates: [[x, y, score], ...]}`. 종합점수 순서를 유지한다. 16시점 입력에서 학습 점수로 다시 정렬한다 |

층 자료가 없으면 `ranker.rank(tick, null)`을 호출한다. 관측 근거가 없거나 후보가 없는 경우 빈 배열이 반환된다. 유한하지 않은 관측값이나 잘못된 행렬 길이는 오류로 처리한다. 동점은 기존 셀 순서를 따르며, 앞에서 뽑힌 셀과 3m 미만이면 제외하고 3m 정확히 떨어지면 허용한다. 이웃 통계는 3m·6m·12m 경계를 포함한다. 특징값은 소수점 넷째 자리까지 반올림하되 정확한 중간값에서는 짝수 쪽을 택하고 float32로 변환한다.

## 대조 범위

개발 보행에는 정답 열을 제거한 입력만 사용했다. 기존 훈련 보행으로만 층별 격자를 재구성하고 동결된 선행 변위와 추정 층으로 Python에서 점수 행렬을 계산했다. Node에는 매 시점의 격자 정보, 행렬과 보조값만 로컬 메모리 파이프로 보냈다. 좌표·유효 여부·특징과 회귀 점수를 Python과 비교한 후, 기존 `route_transfer`의 동결 좌표·점수·강도와 `corridor_posterior`의 입력까지 대조했다. 결과 파일에는 상대 경로별 SHA-256 지문과 집계만 남긴다.

| 개발 자료 | 보행 | 반초 틱 | 격자 시점 | 후보 검사 슬롯 | 유효 후보 | 대조한 특징값 | 빈 시점 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 기본 5개 건물 | 63 | 56,533 | 28,281 | 226,248 | 226,184 | 7,013,688 | 8 |
| 추가 3개 건물 | 9 | 14,739 | 7,372 | 58,920 | 58,731 | 1,826,520 | 7 |
| 합계 | 72 | 71,272 | 35,653 | 285,168 | 284,915 | 8,840,208 | 15 |

모든 대조에서 차이가 0이었다. 빈 시점에는 조사 격자에 해당 추정 층의 자료가 없는 7회가 포함되어 있다. 나머지 8회도 기존 계산에 양수 점수 후보가 없었다. 이 시점은 전체 시점 수에 포함했고, 없는 후보나 위치를 채우지 않았다.

특징값과 최종 점수는 수치 차이를 허용하지 않는다. 마지막 클리핑 전 회귀 출력의 허용 절대 오차는 1e-12다. 이 검증은 두 구현의 계산이 일치하는지 확인한다. 실제 위치 정답을 사용하지 않았으므로 현장 3m·5m 오차나 층별 정확도는 측정하지 않았다. 독립 시험은 열지 않았다.

## 재현

저장소 루트에서 실행한다. 수치 라이브러리 없이도 첫 두 명령으로 공개 집계와 Node 합성 사례를 검증할 수 있다. 세 번째 명령은 연구 환경이 있으면 자동으로 1~601셀 합성 격자에서 Python과 JavaScript 결과도 비교한다.

```powershell
python -B -S -m grid_mobile.verify
node --test grid_mobile/grid.test.mjs
python -B -m unittest -v tests.test_grid_mobile
```

전체 재생에는 기존 훈련 모델과 검증된 로컬 개발 캐시가 필요하다. 복원된 캐시의 경로는 기존 연구 환경 변수를 따른다. 모델과 집계는 아래 순서로 갱신한다.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -B -m grid_mobile.export
python -B -m grid_mobile.parity
python -B -S -m grid_mobile.verify
```
