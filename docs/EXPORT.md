# 외부 위치 추적기용 NPZ 만들기

다른 팀원이 자체 모델로 같은 입력을 재생할 때 쓴다. [실험용 지도](../benchmark/stations.py)와 [모의 센서 생성기](../benchmark/simulate.py)를 [평가 코드](../benchmark/evaluate.py)와 같은 순서로 호출한다. 가중치를 읽어서 추론하거나 C++를 컴파일할 필요는 없다. 지도에 고정된 시설 좌표와 보행 그래프의 정점 번호는 원래 엔진과 일치한다.

## 내보내기

저장소 루트에서 아래 명령 중 하나를 실행한다. 새 폴더만 허용한다. 성공하면 마지막에 `manifest.json`이 생긴다.

~~~sh
python -m benchmark.export --out ../inputs
python -m benchmark.export --out ../gangnam-only --site gangnam
python -m benchmark.export --out ../with-labels --labels
~~~

첫 명령은 3개 역 전부, 둘째는 강남역만 내보낸다. 역은 `gangnam`, `ddp`, `wangsimni` 중 하나다. 셋째처럼 `--labels`를 켜면 채점 파일을 `labels` 폴더로 분리해 쓴다. 추론 담당자에게는 **inputs 하위 폴더만** 전달한다. 원본 파일의 경로 이름에 시설 종류가 들어가므로 내보낸 파일명은 불투명한 키로 바꾼다. 번호, 파일명, 해시, 전체 길이, 미래 관측, 정답은 모델 입력에서 제외한다.

~~~text
with-labels/
  manifest.json
  inputs/
    gangnam/
      graph.npz
      facilities.npz
      walks/
        <키>.npz
    ddp/ ...
    wangsimni/ ...
  labels/
    gangnam/
      <같은 키>.npz
    ddp/ ...
    wangsimni/ ...
~~~

| 역 | 정점 | 수평 간선 | 방향별 시설 연결 | 모의 보행 | 채점 시점 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 강남 | 79,095 | 286,954 | 99 | 32 | 28,120 |
| 동대문역사문화공원 | 49,860 | 179,141 | 66 | 456 | 301,380 |
| 왕십리 | 39,632 | 141,603 | 86 | 668 | 381,800 |
| 합계 | 168,587 | 607,698 | 251 | 1,156 | 711,300 |

이 파일들은 **고정 시험 데이터**다. 국내 지도 모의 보행 289경로에 네 종류의 난수 회차를 적용했다. 현장 휴대폰 로그와 분리해 해석한다. 같은 경로의 회차를 무작위로 학습·검증·시험에 나누면 정답 궤적이 겹친다. 학습 데이터는 [건물 분리를 적용한 생성기](../benchmark/refit.py)에서 따로 만든다.

## 한 보행의 입력

모든 파일은 `np.load(path, allow_pickle=False)`로 연다. 좌표는 역 내부의 로컬 미터 단위다. 두 열의 순서는 x와 z다. 위경도나 고도 값을 섞지 않는다.

| walks 파일의 배열 | 크기 | 의미 |
| --- | --- | --- |
| `t` | N | 시작을 0초로 둔 0.5초 간격 시계 |
| `start_floor` | 스칼라 | 출발 층. 지상 0, 지하 1층 -1, 지상 2층 2 |
| `raw_xz` | N × 2 | 출발 좌표에서 누적한 모의 관성 위치. 첫 행은 알려진 출발점 |
| `pressure` | N | 모의 기압, hPa |
| `steps` | N | 각 0.5초 구간에 검출된 모의 걸음 수. NaN은 수신 없음 |
| `fix_index` | M | 앱 수신 필터를 통과한 위치 관측의 시점 번호. 시각은 `t[fix_index]` |
| `fix_xz` | M × 2 | 관측된 평면 위치 |
| `fix_acc` | M | 수신기가 보고한 수평 정확도, m. 실제 정답과의 거리와는 다를 수 있다 |

시나리오는 `mixed`, 관성 오차 원천은 `test`다. 관성 궤적은 기준 변위에 실측 기반 오차 비율과 잡음을 적용해 누적한 것이다. 원시 가속도계나 자이로의 파형은 포함되지 않는다. 기압과 걸음 수도 합성한 값이다. 위치 관측에는 지연·편향·고정·누락·순간 이동이 섞인다. 추론 시점 i에서는 `fix_index <= i`인 관측만 쓴다. 파일 생성 시 시계·관성 위치·기압·위치 수신 배열은 원래 평가의 체크섬과 대조한다. 걸음 수와 출발 층은 별도 해시로 대조한다. 부동소수점 계산 환경 차이로 기존 체크섬이 달라지면 0.0001 단위로 반올림한 입력도 검사한다.

## 정적 지도와 시설

- `graph.npz`의 `xz`는 V × 2 좌표, `floor`는 층, `height`는 로컬 높이, `paid`는 개찰 안쪽 여부, `zone`은 구역 번호다. `row`는 원본 지도의 점 번호다. 추론 결과로 반환할 정점 ID는 **xz의 0부터 시작하는 행 인덱스**다.
- `edges`는 E × 2 보행 정점 쌍이다. 한 쌍을 한 번 기록하며 양방향이다. `weight`는 각 수평 간선의 길이(m)다. 층간 이동이나 개찰구 통과는 시설 배열로 확인한다.
- `facilities.npz`의 `levels`는 층과 기준 높이다. `links`는 출발 x·z·층, 도착 x·z·층, 시설 종류, 출발 쪽 유료 구분 순서다. 시설 종류는 1 개찰구, 2 계단, 3 승강기, 4 에스컬레이터다. 해당 방향의 행이 있을 때만 연결한다.
- `nodes`는 같은 행 순서로 출발 정점·도착 정점·시설 종류·개찰선 직전 정점·직후 정점이다. 마지막 두 값은 개찰구 외에는 -1이다. `vertical`은 x·z·높이·연결 행 번호로 된 층간 표시용 표본이다. 일부 역에는 비어 있다.
- 강남에는 지도 기본 연결 96개와 엔진에 고정된 연구용 에스컬레이터 연결 3개가 있다. 개별 연결 행 수는 물리적 시설 개수와 다르다. 배경은 [지도 엔진 설명](ENGINE.md)에 있다.

`--labels`를 썼다면 별도 파일의 `t, xz, floor, paid, height`가 정답이다. `events`의 순서는 시점 번호, 시설 종류, 출발 층, 도착 층이다. `route`와 `repeat`는 원본 경로 ID와 0부터 시작하는 회차다. 층을 확정할 수 없는 시점은 NaN이며 채점에서 실패에 포함한다.

## 외부 모델로 한 보행 재생하기

아래 예제는 [기본 추적기](../tracking/pipeline.py)를 실행하므로 C++17 빌드 환경이 필요하다. 외부 모델이라면 `Tracker` 블록을 교체한다. `read_input`은 원래 호출 순서로 6개 인자를 복원한다. 빈도와 단위는 위 표와 같으며 좌표만 x + z·j의 복소수로 변환한다.

~~~python
from pathlib import Path
import numpy as np
from benchmark.export import read_input, viewer_run
from tracking.pipeline import Tracker

site = "gangnam"
folder = Path("../inputs/inputs") / site
with np.load(folder / "graph.npz", allow_pickle=False) as data:
    graph = dict(data)
x, z = graph.pop("xz").T
graph["xy"] = x + 1j * z

sample = next(iter(sorted((folder / "walks").glob("*.npz"))))
t, raw, fixes, pressure, start_floor, steps = read_input(sample)
with Tracker(site, graph, {}) as tracker:
    ids = tracker.track(t, raw, fixes, pressure, start_floor, steps)

viewer_run(site, {sample.stem: ids}, "../external-result")
~~~

`viewer_run`은 추론이 끝난 후 파일 키를 평가 행에 다시 연결한다. 각 결과는 시점별 정점 ID 정수 배열이며 미확정은 -1이다. 여러 보행을 보려면 한 역에서 나온 결과를 한 딕셔너리로 모아 한 번 호출한다. 기존 역별 결과는 덮어쓰지 않는다. 부분 제출 결과는 전체 벤치마크 점수를 대체할 수 없다.

~~~sh
python -m viewer --run ../external-result --open
~~~

[뷰어](VIEWER.md)의 파란색은 고정 비교 대상이고 주홍색은 방금 제출한 결과다. 위 예제에서 추적기를 바꾸지 않았다면 두 궤적이 겹친다.
