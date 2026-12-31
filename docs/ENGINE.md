# 세 역의 이동 추정기가 최종 위치를 정하는 과정

[Engine.track](../map_engine/__init__.py)은 강남·동대문역사문화공원·왕십리의 모의 보행 한 건을 입력받아 0.5초마다 표시할 보행 그래프 정점 번호를 돌려준다. 이전 연구의 `early=True` 설정을 쓴다. 과거 위치를 소급 수정한 궤적은 채점에 쓰지 않는다.

**평가 범위**는 지도에서 만든 모의 보행이다. `raw`는 출발점에 맞춘 누적 관성 좌표다. 실제 가속도·자이로 원시값을 이 함수에 넣을 수 없다. 모의 입력은 [simulate.py](../benchmark/simulate.py)에서 정답 보행의 변위에 따로 보관한 오차 비율과 잡음을 적용해 만든다. 따라서 이 실험은 휴대폰의 자체 위치 제공 서비스나 CNN-GRU부터 이어지는 실측 전체 성능을 측정하지 않는다.

## 빠른 확인

Python 3.12 x64와 저장소의 `requirements.txt`, C++17 컴파일러를 준비한다. 검증한 환경은 Windows x64와 Visual Studio 2022의 데스크톱 C++ 도구다. MSVC를 다른 경로에 설치했다면 x64 Native Tools 명령 프롬프트에서 실행한다.

~~~powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -B -m unittest -v map_engine.regression
~~~

처음 실행하면 [build.py](../map_engine/build.py)가 [native](../native)의 Stage 6~8 C++ 코드를 빌드한다. 빌드 결과는 Windows의 `%LOCALAPPDATA%\Jihagil\map-engine`에 소스별로 캐시된다. 동시 실행 시 각 프로세스가 별도 임시 폴더에서 빌드하고 완성된 라이브러리만 게시한다. Linux와 macOS에는 `CXX` 또는 `c++`를 호출하는 경로가 있으나 여기서 검증한 결과는 Windows 기준이다. 비교 중에는 내부 검사를 해제하는 `python -O`를 사용하지 않는다.

[회귀 시험](../map_engine/regression.py)은 세 역의 첫 보행에서 기존 방식과 최종 방식의 **모든 정점 번호**를 보존한 출력과 비교한다. 1·130·250시점까지만 재생해 미래 관측을 제거해도 같은 접두 결과가 나오는지 검사한다. 위치·걸음 누락, 역순 수신, 잘못된 층과 기압, 정답 필드 혼입, 종료 후 재사용도 확인한다. `oracle.npz`는 추정기가 닫힌 후에만 읽는 기존 출력이다. 적중률을 계산하는 정답 궤적과 구분한다.

## 한 보행에서 각 변화가 미치는 영향

~~~python
from benchmark.stations import load_graph
from map_engine import Engine
from map_engine.regression import example

site = "ddp"
graph = load_graph(site)
args = example(site)
with Engine(site, graph) as engine:
    for intake, gait in [(False, False), (True, False), (False, True), (True, True)]:
        result = engine.track(*args, use_intake=intake, use_gait=gait, details=True)
        print(intake, gait, len(result["accepted"]), result["xy"][-1], result["floor"][-1])
~~~

각 호출은 한 보행을 처음부터 처리한다. 한 프로세스에서 같은 역의 여러 보행을 순서대로 처리할 때는 엔진을 재사용한다. 한 인스턴스를 여러 스레드가 동시에 쓰지 않는다.

| 입력 | 형식 |
| --- | --- |
| `t` | 0초부터 0.5초 간격의 시각 배열 |
| `raw` | 지도와 같은 미터 좌표계의 `x + z * 1j` 복소수 배열. 첫 값은 알려진 출발점 |
| `obs` | `index`는 1부터 시작할 수 있는 엄격한 오름차순 수신 프레임 번호. `z`는 복소수 위치, `acc`는 양수인 수평 오차 반경(m). 세 배열 모두 같은 길이 |
| `pressure` | 양수인 기압 배열. 처음부터 끝까지 같은 단위로 기록 |
| `start_floor` | 출발층 코드. 지상 기준층은 0, 지하 1층은 -1 |
| `steps` | 각 0.5초 구간의 걸음 수. 첫 값은 무시한다. 누락은 NaN, 전체 미수집은 None |

기본 반환값은 `ids`다. 실제 지도 좌표는 `graph["xy"][ids]`, 층은 `graph["floor"][ids]`로 구한다. `details=True`는 여기에 보행 속력(m/s), 첫 번째 선별을 거친 수신 시점 `accepted`, 수신별 이득 `scores`, 최종 지도 제약 전의 목표 좌표 `guide`, 직전 층간 도착 시점 `landing` 등을 함께 돌려준다. `prior`는 중간 후보 정점이다. 비교용 기준선은 반드시 두 스위치를 모두 끈 별도 호출로 계산한다.

## 코드를 바꾸기 전에 볼 지점

1. [map_core.observe](../map_core.py)에서 79개 특징을 ReLU 은닉층 48·24개에 넣는다. 출력 32개는 속력 구간 31개의 분포와 걸음 길이 하나다. 수신별 보정 이득은 별도 트리 모델이 예측한다. `use_intake=False`는 이 첫 선별만 해제한다.
2. [fixes.py](../map_engine/fixes.py)와 [capture.py](../map_engine/capture.py)가 멈춘 위치 관측을 다시 거르고 이동량·신뢰도·기압 변화를 결합한다. [altitude.py](../map_engine/altitude.py)는 높이 변화와 시설 전후 움직임으로 층간 이동 후보를 낸다. [solver.py](../map_engine/solver.py)는 보행 그래프와 시설 연결을 사용해 위치 후보를 갱신한다.
3. [candidates.py](../map_engine/candidates.py)는 후보별 78개 특징을 48·24개 ReLU 은닉층과 8개 출력으로 변환한다. [ranking.py](../map_engine/ranking.py)는 동대문역사문화공원에서 116→32→32→11의 후보 순위 모델 세 개를 쓴다. 강남과 왕십리는 140개 입력에 과거 정보만 쓰는 시간 합성곱을 적용한다. 은닉 채널과 팽창 간격은 각각 64개와 [1,4,12,24], 32개와 [1,2,4]다. 위치 편차 221개 구간의 확률과 잘못 보정할 위험을 비교한다.
4. [progress.py](../map_engine/progress.py)는 걸음 주기와 사용자별 이동 비율을 적응시키고 출발점·층간 도착점에서의 도달 가능 거리를 계산한다. 강남과 동대문역사문화공원은 전후 거리 보정 트리와 도달 가능 거리 제한을 사용한다. 왕십리는 앞 단계의 목표 위치를 유지한다.
5. `use_gait=True`이면 [guide](../map_core.py)가 추가로 학습한 보행 속력과 관성 이동의 차이를 누적하고 층간 도착 때 초기화한다. 마지막 [progress](../native/stage8_progress/native.cpp) 호출이 이동 가능한 표시 정점을 정한다. 이 투영 후 결과를 채점한다.

## 동결된 구성과 교체할 구성

[weights](../map_engine/weights)의 `trust.npz`, `response.npz`, `pace.npz`는 앞단의 고정 모델이다. 역명별 JSON과 NPZ는 초기 후보 평가·선택·이동량 보정 가중치와 시설 연결을 담고 있다. 이 묶음은 재생용 체크포인트로 배포한다. 앞단 모델을 모두 처음부터 학습하는 도구는 이 패키지에 포함하지 않았다. 보행·수신 모델은 [별도 가중치](../map_weights)로 교체할 수 있다. 두 스위치를 꺼도 앞단 모델과 지도 제약은 유지된다.

시설 배열 `links`는 행마다 양 끝의 평면 좌표와 층, 시설 종류, 출발 쪽 유료 여부를 담는다. 종류 1은 개찰구, 2는 계단, 3은 승강기, 4는 에스컬레이터다. 층별 기준 높이는 `level`이며 `nodes`는 같은 그래프에서 시설 양 끝과 개찰선 양쪽 정점을 다시 찾았을 때 일치해야 하는 번호다. 강남의 기본 연결 96개에는 연구용으로 지상에서 지하 1층으로 향하는 3·4·6번 출구 에스컬레이터 3개가 더해졌다. 이는 당시 앱의 표지와 3D 단차 해석에 따른 방향이며 현재 가동 여부는 미확인이다. 지도 변경으로 정점 순서가 달라지면 해당 시설 대응과 참조 출력도 새 버전에서 다시 검증한다.

수신 임계값만 비교할 때는 `Engine(site, graph, threshold=0.05)`처럼 설정한다. [train_map.py](../train_map.py)의 학습 산출물을 적용하려면 아래처럼 가중치 세트를 넘긴다. 원래 설정과 체크포인트를 덮어쓰지 않는다. 새 설정은 검증용 건물에서 고정하고 평가 역은 선택에 쓰지 않는다.

~~~python
import json
from pathlib import Path
import numpy as np

out = Path("runs/new-fold")
with np.load(out / "gait.npz", allow_pickle=False) as a, np.load(out / "intake.npz", allow_pickle=False) as b:
    cfg = json.loads((out / "choices.json").read_text(encoding="utf8"))
    weights = dict(a), dict(b), cfg

with Engine(site, graph, weights=weights) as engine:
    ids = engine.track(*args)
~~~

보행 모델과 수신 모델의 설정에서 생략한 키는 `map_core.FOLDS[site]`의 값을 사용한다. 건물 분리와 학습 절차는 [지도 모델 설명](MAP.md)을 따른다. 모델을 바꾼 결과를 기존 출력과 무조건 일치시키면 개선 여부를 판단할 수 없다. 새 결과는 동일 입력과 정답에 대해 기존 방식과 나란히 채점한다.
