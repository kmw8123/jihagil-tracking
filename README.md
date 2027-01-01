# 지하길 · 지하철역 보행 위치 추적

[국내 보행 연속 지도 매칭](experiments/domestic_match/README.md) · [평지·전체 보행 3m 비교표](experiments/domestic_match/RESULTS.md)

직접 수집한 5개 역의 기록으로 Particle Filter와 HMM을 비교했다. 국내 연구 모듈에는 선택적 보정을 쓰는 `pf_guard`와 고정 학습군의 모델 계수, 평행 통로 예제와 회귀시험이 들어 있다. 국내 원본과 개별 이동 경로는 로컬에 둔다.

지하철역에서 사용자가 **어느 층, 어느 통로에서 얼마나 진행했는지** 추정하는 팀 연구 저장소다. 휴대폰 관성 센서·기압·위치 수신과 역 내부 구조를 이용한다. 알려진 출발점에서 시작하며 길안내 추론에 카메라를 계속 켜 둘 필요가 없다.

**지금 할 수 있는 일**은 3D 지도에서 실패한 위치를 찾아보고, 같은 입력으로 모델을 다시 학습·평가하고, 바꾼 코드가 어느 역의 어떤 구간을 개선했는지 확인하는 것이다. 아래 세 실험에는 배포한 입력과 가중치가 들어 있다. 의존성 설치 후 연구용 PC의 개인 캐시나 원본 ZIP 없이 실행할 수 있다.

[기준 성능 재현](docs/REPRODUCE.md) · [팀 실험 순서](docs/TEAM.md) · [전체 추적기](docs/ENGINE.md) · [3D 뷰어 사용법](docs/VIEWER.md) · [데이터 내보내기](docs/EXPORT.md)

![강남역에서 같은 시점의 모의 보행 정답과 두 모델의 진행 경로를 대조한 화면](viewer/preview.png)

## 1. 지도를 먼저 열어 보기

Python 3.12 x64 환경에서 아래를 실행한다. Windows PowerShell 기준이다. macOS·Linux의 가상환경 활성화 명령은 `source .venv/bin/activate`다.

~~~powershell
git clone --depth 1 https://github.com/kmw8123/jihagil-tracking.git
cd jihagil-tracking
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python datasets.py verify
python -m viewer --site gangnam --open
~~~

**나란히 보기 → 다음 오차**를 누른다. 초록색은 보행 정답, 파란색은 이전 추적기, 주홍색은 보폭 보정과 수신 선별을 더한 추적기다. 역과 경로·회차를 바꾸고 시간대를 이동하며 층, 통로, 전후·좌우 오차와 시설 통과 시점을 확인한다. Ctrl+C로 서버를 종료한다.

## 2. 어떤 수치를 재현하는가

| 실험 | 변경 전 → 후 | 평가 기준 | 직접 살펴볼 코드 |
|---|---:|---|---|
| 3개 역 모의 보행 1,156회 | 279,726 → **294,797 / 711,300** | 층·구역·통로 일치 및 전후 3m, 39.33% → **41.44%** | [보행 그래프](benchmark/stations.py) · [추정기](tracking/pipeline.py) · [채점기](benchmark/grade.py) |
| 해외 IPIN 실측 32회 | 237 → **242 / 801** | 기준점 사이 방향의 전후 3m, 29.59% → **30.21%** | [실측 재현](docs/FIELD_REPRO.md) · [후보 순위](real/rank.py) |
| 국내 휴대폰 거리 보정 | 84 → **96 / 105** | 10초간 이동거리 오차 3m, 평균 절대 오차 1.520 → **1.121m** | [실험 구성](docs/PILOT.md) · [집계 자료 재학습](field_pilot/benchmark.py) |

지도에서는 강남역 **46.70% → 37.75%**, 동대문역사문화공원역 **39.79% → 42.07%**, 왕십리역 **38.42% → 41.23%**다. 전체 점수만 보면 강남역의 악화를 놓친다. 해외 실측의 수평 5m 적중 수도 176개에서 171개로 줄었다.

목표는 처음 방문한 각 역에서 같은 층·통로와 전후 3m를 95% 이상 맞히는 것이다. 세 결과는 서로 다른 정답을 쓴다. 국내 휴대폰 결과에는 한 번의 보행에서 겹치는 여러 구간이 들어 있고 AR 상대 궤적이 기준이다. **국내 역에서 연속적으로 3m 이내 위치를 맞혔다는 의미로 사용할 수 없다.**

## 3. 팀에서 처음 실행할 명령

컴파일러가 없으면 저장된 추정 위치를 다시 채점하거나 모바일·실측 실험부터 시작한다.

~~~sh
python check.py
python evaluate.py --suite stations --mode rescore --out runs/scored
python evaluate.py --suite field --out runs/field
python evaluate.py --suite pilot --out runs/pilot
~~~

전체 3D 추적기를 실행하려면 Windows에서 Visual Studio 2022의 C++ 데스크톱 개발 도구를 설치한다. 아래는 이전·현재 추적기를 센서 입력부터 다시 실행하고, 주요 모델을 재학습해 같은 출력을 얻는지 비교하는 순서다. 기존 출력 폴더는 덮어쓰지 않는다.

~~~sh
python check.py --native
python evaluate.py --out runs/baseline --jobs 3
python train.py --out runs/fit --jobs 3
python evaluate.py --trained runs/fit --out runs/refit --jobs 3
python compare.py runs/baseline runs/refit --out runs/diff
~~~

CNN-GRU까지 다시 학습하려면 `python -m pip install -r requirements-train.txt` 후 `python train.py --suite imu --out runs/imu`를 실행한다. [가중치 재현 범위와 입력 변환](docs/REPRODUCE.md)을 읽고 새 실험은 [팀 실험 지침](docs/TEAM.md)을 따른다.

## 4. 어디를 고치면 되는가

~~~mermaid
flowchart LR
    M["앱의 3D 보행면과 연결부"] --> T["통로와 층 후보 추적"]
    S["모의 관성 이동·걸음·위치·기압"] --> G["보폭 보정·수신 선별"]
    G --> T
    T --> D["화면에 표시할 정점"]
    D --> Q["정답 대조·3D 재생"]
    I["IPIN 실측"] --> C["1D CNN + GRU"]
    C --> R["84개 후보의 순위와 집단 보폭"]
    R --> E["실측 801개 기준점"]
    I -. 관성 오차 분포 .-> S
    P["휴대폰 기록"] --> V["10초 이동거리 보정"]
    A["오프라인 AR 상대 궤적"] -. 평가 .-> V
~~~

| 해보고 싶은 개선 | 문서와 코드 |
|---|---|
| 휴대폰을 돌리거나 주머니에 넣을 때의 이동량 | [IPIN 원자료](docs/IPIN.md) → [16,350개 파라미터의 관성 신경망](docs/INERTIAL.md) → [NumPy 추론](inertial/infer.py) |
| 잘못된 수신 위치와 보폭 보정 | [실측 특징](docs/REAL.md) · [모의 센서 오차 생성](docs/RATIOS.md) · [두 지도 모델](docs/MAP.md) |
| 옆 통로로 이동하거나 계단에서 층을 놓침 | [시설 판단과 후보 선택](docs/ENGINE.md) · [원본 C++ 투영](docs/NATIVE.md) · [작은 통로 실습](docs/GRAPH.md) |
| 별도 추적기를 만들어 같은 입력으로 평가 | [입력·정답 분리 내보내기](docs/EXPORT.md) · [실험 코드](benchmark/evaluate.py) |
| 우리 팀이 새로 기록한 보행 추가 | [Android·iOS 수집기](docs/RECORDER.md) → [센서와 라벨 분리](docs/DATA.md) → [거리 모델](docs/PILOT.md) |

### 데이터 범위와 공유 조건

- 지도는 위 수치를 낸 세 역의 실험용 **수치 지도**다. 강남은 지하길의 서울 S-Map 기반 보행면을 이용했다. 나머지 두 역은 앱의 도식형 통로가 포함된다. 지하길 전체 역의 원본 그래픽·텍스처나 운영용 길안내 앱은 이 저장소의 배포 대상에서 제외했다. 강남의 8개 경로는 승강기 조건이고 세 역 모두 에스컬레이터 탑승 시험이 없다. [지도 구성과 범위](docs/MAP.md)를 참고한다.
- IPIN 파생 입력은 [원저자·출처·CC BY 4.0 및 가공 내역](benchmarks/field/README.md)을 따른다. 이 표기는 IPIN 자료에 한정한다. 뷰어에는 [Three.js MIT 고지](viewer/vendor/THREE-LICENSE.txt)를 포함했다.
- 팀원의 원본 휴대폰 기록, 이동 좌표, 무선 식별자, 인증서나 개인 키를 저장소에 올리지 않는다. 수집기 빌드는 별도 실험용 식별자를 사용한다. 공식 배포 앱과 서명은 변경하지 않는다.
