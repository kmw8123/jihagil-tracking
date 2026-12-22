# 실내 도면에서 보행 가능 영역을 읽기

**0.5m 격자를 통로의 약한 단서로만 사용한다.** 훈련 건물의 실측 표식 중 91.32%는 격자의 가능 영역에 들었지만, 가장 낮은 층의 포함률은 19.44%였다. 지도 바깥으로 나갔다는 이유로 위치를 삭제하거나 벽 앞에서 멈추게 하면 안 된다.

## 자료와 추출

- [Scaled GeoJSON 도면](https://www.kaggle.com/datasets/rafaelcartenet/indoor-location-navigation-scaled-geojson)의 `maps.zip`에서 해당 건물과 층의 압축 항목만 메모리에 읽는다. [원 경진대회 자료](https://www.kaggle.com/competitions/indoor-location-navigation/data)는 한 건물 한 층의 보행 기록과 현장 표시점을 포함한다. 재사용 범위는 제공자의 약관을 따른다. 원본 도면, 좌표, 격자는 이 저장소에 포함하지 않았다.
- 역직렬화 없이 `pickletools.genops`로 바이트 연산만 읽고 단일 WKB 바이트열을 확인한다. 2차원 little-endian Polygon 및 MultiPolygon만 직접 파싱한다. 항목 크기, 정점 수, 유한 좌표, 닫힌 링, 헤더, 끝 바이트와 격자 크기를 검사한다. 입력 데이터 속 객체·함수는 실행하지 않는다.
- 전체 24개 건물에서 도면 항목 139개를 확인했다. 83개가 MultiPolygon이고 56개가 Polygon이었다. 훈련 외 건물에는 형상 파일 확인만 수행했다. 모든 링과 내부 구멍을 포함해 수평선 교차 개수의 홀짝으로 채운다. 경계는 낮은 쪽을 포함하고 높은 쪽을 제외한다. 격자는 도면 경계보다 바깥으로 한 칸 이상의 여백을 둔다.

## 사용

```python
from indoor_geometry import load_grid
grid, origin = load_grid(site, floorNo)  # 0.5m
coarse, origin_1m = load_grid(site, floorNo, step=1.)
```

`site`와 `floorNo`는 입력 파일의 원문 문자열이다. 층 번호는 `F1`, `1F`, `B1` 등을 그대로 사용한다. 좌표는 미터 단위이며 원래 x·y 축과 방향을 유지한다. 읽기 전용 `grid[ix, iy]`는 `(origin[0] + ix*step, origin[1] + iy*step)` 위치에서의 가능 영역 여부다. 실좌표를 조회할 때는 원점을 빼고 격자 간격으로 나눈 뒤 가장 가까운 정수로 반올림한다. 배열 인덱스 범위는 별도로 검사한다. 자료 누락이나 영역 밖은 미확인으로 처리한다. 수직 연결, 개찰구, 일방통행, 공사 및 접근성은 이 도면만으로 확인되지 않는다.

## 훈련 자료에서의 대조

`waypoints.zip`의 `train_waypoints.csv`에서 모든 행의 건물 코드만 먼저 읽었다. SHA-256을 `jihagil-24-v1|`와 코드의 연결 문자열에 적용해 오름차순 앞 16개 건물을 훈련으로 정했다. 이들의 92개 층에서만 좌표를 읽었다. 나머지 건물의 표식·궤적은 채점하지 않았다. [대조 코드](audit.py) · [집계](coverage.json)

| 간격 | 실측 표식 포함 | 1m 이내 | 2m 이내 | 5m 이내 |
|---|---:|---:|---:|---:|
| 0.5m | 41,193/45,107 · 91.32% | 94.64% | 96.36% | 99.39% |
| 1m | 40,467/45,107 · 89.71% | 94.61% | 96.18% | 99.35% |

거리는 표식을 반올림한 격자점에서 가장 가까운 가능 영역 격자점까지의 거리다. 격자 밖에 있는 표식도 전체 분모에 남긴다. 도면과 표식의 정합 여부를 보는 값이며 **위치 추적 정확도가 아니다**. 0.5m 격자에서 y축을 도면 중앙 기준으로 뒤집으면 29.28%, x·y를 반대로 쓰면 16.06%로 떨어졌다. 가용 영역은 전체 격자의 약 18.95%에 해당한다. 건물별 표식 포함률 중앙값은 97.37%, 최저는 56.69%였다. 형상 누락, 표식 편차, 손실된 통로를 분리하기 전에는 강제 경계로 쓰지 않는다.

## 재현

기본 캐시는 저장소 밖 `station-guide/research/tracking-95-cache/indoor/`다. 다른 환경에서는 `JIHAGIL_INDOOR_MAPS`에 개인 캐시의 `maps.zip` 경로를 지정한다. 대조에는 같은 폴더의 `waypoints.zip`과 SciPy가 필요하다. 격자를 읽는 모듈의 외부 의존성은 NumPy뿐이다.

```sh
python -B -m unittest indoor_geometry.test_geometry
python -B -m indoor_geometry.audit
```
