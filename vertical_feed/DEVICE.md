# 지하길 층간 신호 입력 규약

[연구용 JS 모듈](live.mjs) · [Android 수신 단위](../phone_ticks/) · [승강기 모델](../lift_causal/PORTABLE.md) · [기준선의 근거](../door_pressure/) · [입력 검사](live.test.mjs)

위치와 층을 판단하는 지도 모듈은 별도로 둔다. 여기서는 센서만 보며 경로·예정된 이동 시간·노선·도착층·표식 시각을 받지 않는다.

## 두 모델을 별도로 불러오는 방법

[이진 파일 명세](../lift_causal/resources.json)는 고정되어 있다. 로컬 경로는 연구 프로젝트에서 다음과 같이 얻는다. 가중치나 원자료를 소스에 넣지 않는다.

```python
from lift_causal.package import private
motion = private("lift-causal-v1.bin")
pressure = private("lift-pressure-v1.bin")
```

| 입력 순서 | 사양 | 바이트 | SHA-256 |
|---|---|---:|---|
| 1 | lift-causal-v1.bin · JGL1 · 가속도 27개 특징 · 160개 나무 | 720,996 | 3377b4493c7e3dac4490949cbe66f64b0f1c219135a49a80ff8c25dcaa58dacb |
| 2 | lift-pressure-v1.bin · JGP1 · 가속도·자이로·기압 36개 특징 · 128개 나무 | 959,328 | c683333ed50cc992c17b3c49863d3792d6e748df62e6705a0272f6671be83905 |

첫 번째 [JGL1](../lift_causal/package.py)은 리틀 엔디언 uint32 머리말 4개, 나무 시작 위치와 끝 위치, 분기 코드 배열, float64 임곗값·잎 점수 배열로 구성된다. 두 번째 [JGP1](../carry_pressure/export.py)은 uint32 머리말 8개, 시작 위치, 분기 코드, float64 임곗값, 중복을 제외한 5개 분류 확률 배열을 쓴다. 기존 로더가 크기, 구조, 지문을 각각 확인한다.

Vite에서는 실행 모듈과 두 이진 파일을 분리한다. 이진 파일은 테스트 기기 내부에서만 제공하고 이미 메모리에 있다면 ArrayBuffer 또는 Uint8Array를 그대로 넘긴다. 프로젝트 전체나 캐시 디렉터리 전체를 정적 경로로 공개할 필요가 없다. 아래 예시의 두 URL은 신뢰하는 로컬 실행 환경이 두 파일만 각기 연결한 뒤 전달한다. Web Crypto의 `crypto.subtle`이 필요하다.

```js
import { loadVertical } from './live.mjs'

async function bytes(url) {
  const r = await fetch(url, { cache: 'no-store' })
  if (!r.ok) throw new Error('모델을 읽지 못했습니다')
  return r.arrayBuffer()
}

const [motion, pressure] = await Promise.all([bytes(motionUrl), bytes(pressureUrl)])
const model = await loadVertical(motion, pressure)
const feed = model.newSession()
function onTick(batch) {
  const row = feed.update(batch)
  if (row.updated) onNewEvidence(row)
}
// 각 보행을 종료할 때 feed.close()
```

## 입력과 시간

`PhoneTicks.step(dueNs)`가 반환한 객체를 그대로 보낸다. 휴대전화 센서의 경과 시각과 수신 시각은 같은 시작점을 쓴다. 수신기는 250ms 경계가 지난 메시지를 이전 프레임에 끼우지 않는다. 원본 Android 기압은 hPa라면 수신기 `baro`에 전달하기 전 100을 곱한다. 25,000~115,000Pa를 넘는 관측은 전단에서 누락으로 세야 한다. 이 모듈이 받는 `pressure`는 이미 hPa다.

- `seconds`는 0.25부터 시작해 매번 0.25씩 증가한다. 신호가 없을 때도 빈 배열로 호출한다. `accel`은 중력 포함 m/s²이고 `gyro`는 rad/s, `gravity`는 m/s²다. 세 채널 모두 [경과 초, x, y, z] 순서다. 중력은 별도 입력이 있어도 원가속도에 다시 더하지 않는다. 가속도 모델은 크기를 사용한다.
- `pressure`는 [경과 초, hPa] 배열이다. 선택 키 `pressureHpa`가 있으면 마지막 측정값과 같아야 하며 측정이 없을 때는 null이다. 각 채널의 시각은 구간 안에서 엄격히 증가해야 한다. 첫 묶음만 0초 관측을 포함할 수 있다.
- 출력의 `seconds`는 해당 판단 시계다. 두 묶음을 결합하므로 0.5초마다 `updated`가 참이다. 그 사이에는 최근 높이 정보만 보존하며 방향과 경보는 반복하지 않는다. 휴대전화의 실제 화면 표시 시각은 별도로 기록한다.

## 출력 사용법

| 값 | 해석 |
|---|---|
| pressureReady · pressureSeconds | 현재 0.5초의 기압 측정과 높이 기준이 모두 있으면 참이다. 최근 압력 시각은 경과 초로 표시한다. 현재 기압이 없으면 null이다. |
| heightM · baseSeconds | 마지막 반초의 중앙 기압과 첫 안정 기준 사이의 상대 높이(m)와 기준이 정해진 시각(초)이다. 기준이 없거나 현재 관측이 빠지면 높이는 null이다. 서로 다른 기준 시각의 높이를 빼지 않는다. |
| deltaM | 가장 최근 최대 12초의 기압 프로필 양끝의 변화다. 현재 관측이 있고 1초 넘게 관측한 8개 이상의 값이 필요하다. 양수는 상승, 음수는 하강이다. |
| direction | 최근에도 같은 방향으로 충분히 변화할 때 상승 +1, 하강 −1이다. 0은 증거 부족을 포함한다. 기준점이 안정되기 전에도 방향은 나올 수 있다. |
| liftEvents | 새로 전달된 승강기 대기 경보 목록이다. 각 항목은 방향 direction, 센서 시계 판정 시점 decisionTime(초), 해당 전달 프레임 deliveredMs(ms)로 구성된다. 마지막 항목이 가장 최근이다. |
| liftDirection | 같은 프레임의 경보가 하나 이상 있고 서로 같은 방향일 때만 +1 또는 −1이다. 무경보와 방향 충돌은 모두 0이다. |

기압의 최근 움직임과 승강기 경보는 같은 기압 신호를 공유할 수 있다. 둘을 독립적인 증거 두 개로 세지 않는다. 안정 기준이 단절되면 다른 기준에서 직접 비교할 수 없다. 에스컬레이터와 계단을 센서만으로 구별하지 않는다. 정차 뒤에도 최근 2초의 변화가 남을 수 있다. 어느 출력도 도착층을 확정하지 않는다.
