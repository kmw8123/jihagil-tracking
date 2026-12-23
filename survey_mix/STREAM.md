# 온라인 위치 보정 모듈

[JavaScript 보정기](stream.mjs)는 단말에서 실행할 수 있게 외부 라이브러리 없이 작성했다. 웹 또는 앱에서 반초마다 **선행 위치, 격자 보정 후 위치, 센서 이동량, 격자 후보**를 받을 때만 쓸 수 있다. GPS 위도·경도만 입력하면 동작하지 않는다. 새 모델을 지하길에 기본 탑재하지 않았다.

## 실측 재생 대조 결과

| 조건 | 반초 입력 | 모델별 출력 대조를 합친 수 | 시점당 보정 시간 중앙값 / 95백분위 |
|---|---:|---:|---:|
| [연구](parity-research.json) | 56,533 | 169,599 | 0.726 / 0.992ms |
| [Wi-Fi·BLE 제외](parity-phone.json) | 56,533 | 169,599 | 0.750 / 1.009ms |
| [별도 3개 건물](parity-external.json) | 14,739 | 44,217 | 0.805 / 1.133ms |

세 모델의 총 383,415회 출력에서 좌표 차이가 0.000001m를 넘은 경우, 층 불일치, 한쪽만 미확정인 경우가 모두 0건이었다. 미확정 13개 시점은 세 모델 모두 동일하게 미확정으로 처리했다. 같은 보행을 여러 조건에서 반복 재생했다. 표의 시간은 이 PC의 Node.js에서 각 모델의 update 호출을 측정한 값이다. GPS와 관성 센서 수신, 지도 조회, 화면 렌더링, 휴대폰 실행 시간은 포함하지 않는다.

## 입력

모든 좌표는 같은 원점에서 동쪽과 북쪽으로 떨어진 거리(m)다. 입력할 때 위치 좌표와 이동량을 구분한다.

| 변수 | 매 반초 넘기는 값 |
|---|---|
| raw | 격자 보정 전 위치 [동, 북, 층]. 미확정이면 null |
| view | 격자 보정 후 화면 위치 [동, 북, 층]. 미확정이면 null |
| delta | 이번 반초의 관성 이동량 [동, 북]. 이 값을 추정 화면의 차분으로 대신하면 학습 조건이 달라진다 |
| grid | 0부터 시작해 짝수 번째에만 최대 여덟 개 [동, 북, 점수] 배열. 후보가 없으면 빈 배열, 홀수 번째에는 null |

입력 방향과 단위가 다른 경우 상위 추정기가 먼저 변환한다. 스트림이 끊긴 동안에도 반초 간격은 유지한다. 다른 보행을 시작할 때 `reset()`으로 이전 이력을 지운다. 원본 지도와 화면 추정층이 다르거나 미확정이면 같은 층의 보정 이력을 새로 시작한다.

## JavaScript

아래 함수의 첫 번째 인수는 가중치 파일을 읽어 만든 객체다. 두 번째 인수에는 앞서 설명한 같은 시계의 관측을 순서대로 넣는다.

```js
import { Tracker } from './stream.mjs'

export function* track(weights, ticks, mode = 'research') {
  const model = new Tracker(weights, mode)
  for (const {raw, view, delta, grid} of ticks) {
    yield model.update(raw, view, delta, grid)
  }
}
```

응답은 [동, 북, 층] 또는 null이다. 보정으로 층을 바꾸지 않는다. 모듈 하나당 최대 25개 반초의 위치 이력을 쓴다. 현재 화면을 포함한 최대 12개 후보를 평가한다. 2회 연속 같은 방향의 보정 요청이 있고 두 목표가 이동량을 고려해 3m 안에서 일치해야 보정에 들어간다. 원래 화면으로 돌아가는 과정까지 속도 상한을 적용한다.

## Python

```python
from survey_mix.portable import load
from history_rank.stream import Tracker

def track(ticks, variant='route', mode='research'):
    model=Tracker(load(variant), mode)
    for raw, view, delta, grid in ticks:
        yield model.update(raw, view, delta, grid)
```

Python에서는 `delta`가 복소수 동 + 북 × 1j이고, `grid`는 복소 좌표 배열과 점수 배열을 순서대로 담은 튜플 또는 None이다. 미확정 위치는 원소 3개를 NaN으로 만든 배열로 넘긴다. 자세한 사용법은 [기존 스트리밍 코드](../history_rank/stream.py)에 있다.

## 모델 파일과 모드

- [route](weights-route.json)는 같은 동선까지 제외한 기존 모델이다. [session](weights-session.json)은 현재 보행을 제외한 방식이고, [mixed](weights-mixed.json)는 두 가지 분할에 각각 절반의 학습 가중치를 부여했다. 변경된 부분은 무선 포함 훈련 자료다.
- `research`는 기존 무선 포함 연구 화면, `phone`은 Wi-Fi와 BLE를 가린 화면, `external`은 별도 3개 건물의 기존 개발 화면을 사용한다. 모드가 센서를 끄거나 켜지는 않는다.
- 각 모델은 회귀 트리 140개로 구성된다. 64개 실수 입력을 단정밀도로 반올림한 뒤 문턱값과 비교한다. 노드는 [입력 번호, 문턱값, 이하인 경우의 노드 번호, 초과인 경우의 노드 번호]다. 말단은 실수 하나이며 절편과 각 트리의 말단 값을 합한다. 출력은 위치를 바꿀 때 기대하는 점수 차이로, 확률이 아니다.
- [파이썬 대조](parity.py)와 [Node.js 재생](parity.mjs)은 매 반초 가중치별 실제 출력 차이를 확인한다. PC에서 같은 입력을 재생하는 검사이며 Android·iPhone 현장 측정은 별도로 필요하다.
