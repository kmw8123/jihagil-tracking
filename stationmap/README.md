# 지하길 역 지도와 위치 필터 연결

로컬에 보관한 지하길 PC 앱의 정적 보행 정보를 읽습니다. 강남역(`gangnam`), 동대문역사문화공원역(`ddp`), 왕십리역(`wangsimni`)을 지원합니다. 원본 앱의 폴더를 인자로 지정해야 합니다. 지도의 원본 좌표, 노드 목록, 변환한 점군을 이 저장소에 복사하거나 자동 저장하지 않습니다. Python 3.10 이상, NumPy, SciPy가 필요합니다.

## 사용법

저장소 루트에서 아래와 같이 사용합니다. 출발 위치는 길안내 시작 시 사용자에게 확인한 노드입니다. 예시에서 출발 시각은 측정 시작과 같다고 가정합니다. 측정이 먼저 시작됐다면 실제 안내 시작까지 지난 초를 넣습니다.

```python
from stationmap import load_station
from recorder.bridge import load_signals
from tracking.motion import encode
from tracking.filter import filter_path

def predict_trip(app_root, local_zip, model, station_id, start_id, start_seconds):
    station = load_station(app_root, station_id, spacing_m=1.0)
    start = station.reference(start_id, t_s=start_seconds)
    signals = load_signals(local_zip)
    obs = encode(signals, t0=start[0])
    path, spread = filter_path(signals, obs, start, station.geo, model)
    return obs["t"], path, spread
```

`station.node_names`는 중복되지 않는 앱 노드 ID를 반환합니다. 세 역 모두 `exit-1`이 있습니다. `station.reference("exit-1")`의 결과는 [0초, 위도, 경도, 층]입니다. 동일 표시명이 여러 위치에 쓰일 수 있으므로 화면의 한글 이름을 임의로 한 지점에 연결하지 않습니다.

- `station.geo["origin"]`은 앱 XZ 원점의 [위도, 경도]입니다. `station.projection.wgs84([x,z])`는 앱의 원래 수평 좌표를 WGS84 [위도, 경도] 도 단위로 바꾸고 `original_xz([lat,lon])`는 역변환합니다.
- `geo["xyz"]`는 [동쪽, 북쪽, 위쪽] 순서의 미터 단위 점들입니다. 수평으로는 `tracking.train.xy`와 같은 국소 환산식을 사용합니다. 수직은 **원본 앱이 저장한 지도 높이**입니다. 실제 등고나 기압계로 독립 검증한 해발고도는 없습니다. 지도마다 높이 원점이 다르므로 역 사이의 높이 차이로 쓰지 않습니다.
- `geo["levels"]`의 G는 0, B1은 -1, 2F는 2입니다. `geo["heights"]`에 대응하는 층별 지도 높이를 담습니다. `geo["height"]`는 저장된 인접 높이 차의 중앙값입니다. 왕십리역의 B3처럼 비어 있는 층을 추정해서 채우지 않습니다. 강남역 B1 안에서도 단차가 있어 통로상의 실제 모델 높이와 해당 층 대표 높이는 다를 수 있습니다.
- `spacing_m`은 정적 선분을 분할할 때의 최대 3차원 간격입니다. 기본값은 1m이며 0.25–2m로 바꿀 수 있습니다. 기존 꼭짓점과 각 시설의 곡선·중간 높이를 보존합니다. 필터가 가까운 보행 공간에 가중치를 주는 자료로 사용합니다. 점이 없는 곳이 벽이거나 통행 금지라는 뜻은 아닙니다. 원본의 통행 폭, 벽 충돌, 개찰구 유료 구역 및 에스컬레이터 운행 방향을 강제하지 않습니다.

## 측정 지점과 채점 분리

기준점 번호와 노드 ID의 대응은 측정 전에 확인하고 로컬에 따로 보관합니다. 앱 내 좌표와 현장 통과 지점의 일치 여부를 검수하지 않았다면 아래 결과는 지도상 지점 대조에만 씁니다. 노드의 위치를 모델 추정으로 보정하거나 출발점 외의 지점 정보를 필터로 전달하지 않습니다.

```python
from recorder.bridge import load_points

def score_references(station, local_zip, point_to_node):
    marks = load_points(local_zip)
    return station.references(marks, point_to_node)
```

`point_to_node`는 정수 지점 번호를 키로, 노드 ID를 값으로 둡니다. `references`는 재방문을 포함한 모든 수동 시각을 그대로 둔 [초, 위도, 경도, 층] 배열을 반환합니다. 시간 역전, 알 수 없는 번호, 노드 누락을 발견하면 실패합니다. 채점 시 알려진 출발점을 별도로 제외합니다. 지점이 드문 기록은 관측한 지점만 채점합니다. 지점 사이의 정답을 시간 보간으로 생성하지 않습니다.

## 좌표와 보행 자료

- 원본 앱의 `src/domain/georeference.ts`와 `src/domain/stationGeo.ts`에서 역별 배치 인자를 읽습니다. EPSG:5186 투영식과 역별 축 변환을 적용합니다. 동대문역사문화공원역은 기존 세 노선의 회전이 이미 반영돼 있습니다. `stationGeo.test.ts`에 보존된 원본 proj4 기준점 검사가 실패하면 변환을 중단합니다. 검증 가능한 자료가 없는 역도 같은 방식으로 중단합니다.
- 강남역의 `public/position-lab-map.json`에서 등록된 전체 노드와 보행 선분, 층간 시설을 사용합니다. 실제 운용 앱의 `gangnam-isometric-catalog.json` 개찰구 통로 및 동일 원본의 `gangnam-facility-access.json`, `stationSlopeStairs.json` 형상을 더합니다. 원본 출처 해시와 카탈로그 일치 여부를 확인합니다. 일방통행이나 실제 가동 상태를 추론하지 않습니다.
- 나머지 두 역은 `src/data/ddp.json`, `src/data/wangsimni.json`의 전체 보행 그래프에서 `interchange.ts`의 출발 층·경유점·도착 층 규칙을 적용합니다. 기존 앱이 단순화해 둔 구간은 이 어댑터도 동일한 한계를 가집니다. 
- 세 역 모두 사전에 고정된 전체 그래프가 입력입니다. 시험 이동자의 목적지, 선택 경로, 층 정답 및 실측 궤적을 지도 생성에 사용하지 않습니다.

## 로컬 검증

```powershell
python -B -m stationmap.check <로컬-앱-소스-폴더>
```

원본 TypeScript와 교차 검사할 때는 신뢰하는 로컬 앱에서만 위 명령 끝에 `--compare-app`을 추가합니다. 이 옵션은 Node.js로 원본 `stationGeo.ts`를 실행합니다. 일반 지도 읽기에는 Node.js가 필요 없습니다. 검사에서는 좌표나 개인 이동 기록을 출력하지 않습니다.

| 역 | 원본 등록 지점 | 정적 경로 조각 | 1m 이하 간격의 점 | 원본 proj4 기준점 수 | 기준점 변환 차이 최댓값 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 강남 | 69 | 2,162 | 25,151 | 1 | 0.000000m |
| 동대문역사문화공원 | 118 | 147 | 4,029 | 3 | 0.005582m |
| 왕십리 | 173 | 212 | 3,983 | 2 | 0.005075m |

현재 앱에서 360개 지점을 원본 TypeScript와 양방향 대조했습니다. 원본 좌표의 반올림을 포함하는 proj4 기준점 비교와, 같은 노드를 두 구현으로 변환하는 비교를 구분합니다. 후자의 최대 차이는 세 역 모두 0.00001m 미만입니다. 이 수치는 **코드 변환 오차**입니다. 현장 위치 오차의 상한이 아닙니다. 추가로 점군 안의 모든 노드 위치, 경로 사이의 허위 연결 방지, 지점 재방문, 입력 오류 처리, 합성 기압의 층 선택과 무GPS 정지 상태에서 필터의 출발 위치 유지를 확인했습니다.
