# 무선 수신 이력을 반초마다 계산하기

[RadioGate](receiver.mjs)는 Wi-Fi 또는 BLE 수신 여부가 얼마나 최근까지 이어졌는지 수치로 요약한다. 위치와 층, 송신기 이름, 전파 세기는 받지 않는다. `trust`는 수신 이력에 따른 가중치이며 현재 위치를 맞힐 확률로 해석할 수 없다.

## 앱에서 호출하기

```js
import { RadioGate } from './receiver.mjs'

const receiver = new RadioGate()
for (const [t, wifi, ble] of frames) {
  const { age, recent, count, trust, scale } = receiver.push(t, wifi, ble)
  // 이 틱의 보정 단계에 계산 결과를 전달한다.
}
```

한 보행마다 새 인스턴스를 만든다. `t`는 초 단위로 단조 증가하는 유한한 숫자이고 `wifi`와 `ble`은 참·거짓 값이다. **수신이 없었던 반초에도** `push(t, false, false)`를 호출한다. 한 틱에 두 종류를 모두 수신해도 한 번으로 센다.

입력이 잘못됐거나 시각이 이전과 같거나 작으면 상태를 건드리지 않고 예외를 낸다. 직전 시각과의 차이가 0.5초에서 0.000001초를 초과해 벗어나면 이력을 모두 지운 뒤 현재 입력을 첫 틱으로 처리한다. 수신 여부는 최근 40틱만 유지한다.

|반환값|계산|
|---|---|
|`age`|마지막 수신 이후 경과 틱 수 × 0.5초. 최근 40틱에 수신이 없으면 20초|
|`recent`|현재를 포함한 최근 10틱의 수신 횟수|
|`count`|현재를 포함한 최근 40틱의 수신 횟수|
|`trust`|아래 계산에 따른 0~1 가중치|
|`scale`|시작 또는 이력 초기화 직후 인덱스 0~9는 0, 인덱스 10부터 위 가중치의 보수|

```text
clip(x) = min(1, max(0, x))
trust = max(clip(1 - age / 5), clip((count - 1) / 3) × clip((20 - age) / 10))
scale = 1 - trust                    (인덱스 10부터)
```

마지막 수신 후 5초가 되면 일회성 수신의 영향은 사라진다. 40틱 안에 수신이 네 번 이상 남아 있으면 마지막 수신 후 10초까지 `trust`가 1이다. `recent`는 별도 진단값이다.

## 대조와 검사

저장소 루트에서 `node radio_gate/compare.mjs`를 실행하면 [대조 도구](compare.mjs)가 표준입력의 JSON 한 줄을 한 보행으로 처리한다. 각 줄의 입력은 `[[t,wifi,ble], ...]` 형식이며 출력은 같은 길이의 객체 배열이다. 빈 보행은 `[]`로 전달한다. 입력과 출력 모두 한 줄마다 독립적이며 파일에 기록하지 않는다.

```json
[[0,true,true],[0.5,false,false]]
```

```json
[{"age":0,"recent":1,"count":1,"trust":1,"scale":0},{"age":0.5,"recent":1,"count":1,"trust":0.9,"scale":0}]
```

`node --test --test-concurrency=1 radio_gate/receiver.test.mjs`로 [합성 검사](receiver.test.mjs)를 실행한다. 두 관측 구간의 경계, 초기 10틱, 중복 수신, 끊김, 잘못된 입력, 2,500틱의 직접 합산 대조와 여러 줄 입출력을 검사한다. 실제 보행 자료 없이 실행할 수 있다.
