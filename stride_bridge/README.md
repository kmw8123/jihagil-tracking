# 보행 속도 모델의 오프라인 실행과 검증

[GraphWalker](https://doi.org/10.5281/zenodo.20374956)의 첫 구역 FF_p1에서 걸은 42건으로 학습한 속도 회귀기를 자바스크립트에서 실행한다. [개발 자료 사용 규칙](../graph_walker/PLAN.md)과 [동결한 환경](../graph_walker/freeze.json)을 유지한다. 입력은 [prepare](../graph_walker/pace.py)가 만든 특징 24개와 유효 여부다. 원시 센서 전처리, 이동 방향, 지도 위의 위치 및 층 판정은 이 검증의 범위 밖이다.

## 대조 결과

[전체 집계](agreement.json)에서 오차 열 순서는 원시 속도, 필터 속도, 상태다. Python과 JS가 같은 입력에서 같은 출력을 내는지 각 시점의 64비트 표현으로 비교했다.

| 구분 | 보행 횟수 | 전체 시점 | 이동 | 정지 | 결측 | 세 출력의 불일치 수 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FF_p1 실측 | 42 | 10,757 | 10,754 | 3 | 0 | 0 / 0 / 0 |
| 경계값 합성 | 2 | 16 | 10 | 2 | 4 | 0 / 0 / 0 |

합성 자료에서는 같은 입력을 두 번 재생해 새 보행에서 필터가 초기화되는지, 정지 문턱 바로 위와 아래에서 결과가 정확한지, 결측 후 속도가 올바르게 이어지는지 확인했다. 실측의 상태별 수는 필터가 판단한 횟수다. 독립 관측자가 확인한 정지 정답은 없다. 이 자료는 회귀기의 학습에도 사용했다. 따라서 이 결과는 이식 일치도만 보여주며 새로운 환경에서의 위치 오차나 역별 95% 달성 여부는 측정하지 않는다.

## 앱 입력과 출력

```js
import {decode, Pace, INTERVAL_MS} from './stride_bridge/live.mjs'

const model = decode(bytes)
const walk = new Pace(model)
const {raw, speed, status} = walk.step(features, ok)
const metres = speed * INTERVAL_MS / 1000
```

- `bytes`는 검증한 로컬 모델의 ArrayBuffer 또는 Uint8Array다. 모델은 공유해도 되며 보행마다 새 Pace를 만들거나 `walk.reset()`을 호출한다.
- 보행 시작 후 250ms부터 250ms 단위로 시간순 호출한다. `features`는 유한한 수 24개인 Float64Array 또는 수 배열을 권장한다. [dev.features](../graph_walker/dev.py)의 첫 16개와 [pace.cadence](../graph_walker/pace.py)의 뒤 8개 순서를 지킨다. 트리에서는 scikit-learn과 같이 특징을 float32로 변환한다. 정지 판정에서는 반올림 전 첫 번째 값이 필요하다.
- `ok`에는 해당 시점의 센서 유효 여부를 불리언으로 전달한다. 특징을 구하지 못한 시점에는 `walk.step(null, false)`를 호출한다. 입력이 없는 시점도 빠뜨리지 않는다.
- `raw`는 회귀기 출력이다. 특징이 없으면 null이다. `speed`가 위치 적분에 쓰는 수평 속도이며 단위는 m/s다. `status`가 missing인 시점은 측위 평가 시 누락으로 분리한다.
- `ok`가 거짓이면 missing, 참이면서 첫 특징이 0.14 미만이면 stopped다. 두 경우 모두 속도를 0으로 출력하고 필터 기억값은 보존한다. 나머지는 moving이다. 초기 기억값은 1.1이며 이동 시 매번 이전 값의 80%와 0.45~1.85 사이로 제한한 새 회귀 속도의 20%를 더해 갱신한다.
- 전처리부터 검증하려면 동일 시각의 특징 24개, 유효 여부, 회귀 출력과 필터 출력을 각각 대조한다. 보행 방향이나 목적지, 보행 종료 시각, 정답 좌표는 JS 회귀기 입력에 들어가지 않는다.

## 로컬 모델과 재현

[검증기](verify.py)는 동결한 설정을 확인한 뒤 `freeze.frozen()`을 통해 `train_one()`을 한 번 실행한다. ExtraTreesRegressor는 나무 96개, 최대 깊이 9, 잎별 최소 표본 24개, 시드 20261225, 단일 작업으로 학습한다. 모델의 내부 배열 지문이 기존 값과 일치해야 직렬화한다. 기준 환경은 Python 3.12.2, NumPy 2.5.1, scikit-learn 1.8.0, Node.js 24.24.0이다.

저장 경로는 `%LOCALAPPDATA%/Jihagil/graphwalker-20374956/stride-ffp1-v1.bin`이다. 모델 한 개의 크기는 221,804바이트이며 노드는 18,466개다. 원본 자료, 가중치와 개별 관측값은 저장소에 넣지 않는다. 24개 특징, 유효 여부와 초기화 표시만 메모리 파이프로 Node에 전달한다. [직렬화 코드](packing.py)는 리틀엔디언으로 다음을 순서대로 기록한다.

| 구간 | 레이아웃 |
| --- | --- |
| 머리부 | ASCII JHPACE01, uint16 네 개로 특징 수·나무 수·최대 깊이·예약값 0 |
| 나무별 | uint16 노드 수 다음에 전위 순회한 노드들 |
| 노드 | int16 특징 번호, uint16 오른쪽 자식의 나무 내 인덱스, float64 분기 문턱 또는 잎의 예측값 |
| 꼬리 | 앞의 모든 바이트에 대한 CRC32, uint32 |

왼쪽 자식은 항상 다음 노드다. 잎은 특징 번호 −1, 오른쪽 인덱스 0이다. 로더는 구조와 체크섬을 검사한다. 배포할 모델을 선택할 때는 [검증 기록](agreement.json)의 SHA-256과도 대조한다.

아래 명령은 연구 저장소 루트에서 실행한다. 첫 두 명령은 로컬 모델과 원본 자료 없이도 실행할 수 있다.

```powershell
python -B -m unittest discover -s tests -p 'test_stride_bridge.py' -v
node --test stride_bridge/live.test.mjs
```

전수 대조에는 기존 로컬 원본 세 파일 `batch_FF_1.csv`, `IMU.zip`, `Ground Truths.zip`이 필요하다. 첫 구역의 포함 대상만 읽는다. `--export`는 파일이 없을 때만 만들고, 기존 파일은 모든 바이트를 비교한다. 집계 기록이 이미 있는 경우 아래 명령으로 재검산한다. `--record`는 최초 집계 파일 생성에만 사용한다.

```powershell
python -B -m stride_bridge.verify --export
```
