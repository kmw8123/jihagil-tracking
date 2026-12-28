# 역 시설의 지도 관측 입력

이 폴더는 앱의 정적 시설과 접점을 로컬에서 읽는다. 모델이 어떤 시설에 접근했는지 따져 볼 후보를 제공한다. 위치 추론·채점·경로 선택·운영 허가는 수행하지 않는다. 지도 좌표와 시설별 출력은 파이프로만 전달하며 저장소에 넣지 않는다. 공개 가능한 검사 결과는 좌표가 빠진 집계로 한정한다.

## 실행

jihagil-tracking 루트에서 Node.js로 실행한다. 기본 입력은 형제 폴더 station-guide이며 앱에 설치된 Vite와 기존 지도·내비게이션 모델을 사용한다. 다른 로컬 앱 작업본은 `--app <절대경로>`로 지정한다. 신뢰하는 로컬 작업본의 TypeScript 모듈을 실행하므로 임의의 외부 폴더를 사용하지 않는다.

```powershell
$env:UV_THREADPOOL_SIZE='1'
$env:GOMAXPROCS='1'
node --single-threaded facility_update/maps/export.mjs --mobile --summary
node --single-threaded facility_update/maps/export.mjs --station st-0150 --summary
node --single-threaded --test --test-concurrency=1 facility_update/maps/maps.test.mjs
node --single-threaded facility_update/maps/audit.mjs
```

`--summary`를 빼면 실제 좌표가 출력된다. 터미널 로그·공유 파일을 피하고 아래처럼 직접 소비한다. 한 역은 객체 한 개, `--mobile`은 3개 배열, `--all`은 105개 배열이다. 좌표가 든 결과를 Git이나 외부 실험 추적 사이트에 전송하지 않는다.

```python
from pathlib import Path
from subprocess import run
import json
root = Path("facility_update/maps")
data = run(["node", "--single-threaded", root/"export.mjs", "--mobile"],
           stdout=-1, check=True).stdout
stations = {item["station"]:item for item in json.loads(data)}
gangnam = stations["st-0222"]["links"]
```

PC 보행 엔진을 같은 세션에서 사용할 때는 다음처럼 호출한다. 두 번째 인자를 생략하거나 null로 두면 PC 1호선 102곳을 순차 방문한다. 메모리에 각 역의 원본을 계속 붙들어 두지 않는다. 가공한 정적 후보만 추론기에 보내고, 앱 원본 객체의 행선지나 경로 기록을 추론 입력에 사용하지 않는다.

```js
import {extended} from './facility_update/maps/pc.mjs'
const visit = async (app,map,row) => {
  // map.walk, map.nearest and app.stationFloorLabel are available here.
}
for await (const row of extended('../station-guide', 'st-0150', visit)) {
  // The callback completed immediately before this row was yielded.
}
```

## 해석

[2026-12-28 재현 집계](summary.json). 105역의 지도 입력을 모두 읽었고 102개 1호선 지도 지문과 장면 원본 대조에서 변경 0건이었다. 아래 값은 각 유형의 **관측 후보 / 모델 레코드**다. 실제 역의 시설 총수, 경로 구현률, 위치 추적 성공률과 분리한다. 기초 자료에서 제외된 레코드는 별도 excluded에 있으며 한 레코드에 여러 보류 사유가 있을 수 있다.

|범위|개찰구|계단|승강기|에스컬레이터|
|---|---:|---:|---:|---:|
|강남|72/72|0/22|28/30|0/44|
|동대문역사문화공원|10/10|44/46|12/12|0/14|
|왕십리|14/14|48/48|24/24|0/18|
|PC 1호선 102역|544/550|771/1,754|431/438|347/419|
|105역 합계|640/646|863/1,870|495/504|347/495|

합계 3,515개 중 2,345개가 정적 관측 후보다. 창동 내부 네 대에는 다섯 개의 방향별 모델 연결이 대응한다. 서울 두 건과 합쳐 승강기 일곱 레코드를 추가 보류했다. 신설동 두 대와 종로3가 한 대는 공개 모델 목록에 없어 이 분모에서 뺐다. 1호선의 닫힌 유료 경계 430개와 이용한 개찰구에 따라 판정이 다른 환승 경계 3개도 별도다.

- 모든 점은 원본 앱의 역별 로컬 [X,Y,Z] 미터다. XZ가 수평, Y가 위다. 서로 다른 역 사이에 원점이나 Y를 공유하지 않는다. stationmap의 [동,북,위] 변환 결과와 다르다.
- `station`은 앱 역 ID, `key`는 원래 앱 키다. `links[]`는 id, physicalId, directionId, kind, from, to, direction, directionKnown, provenance, eligible, why를 갖는다. 각 끝은 point, floor, paid, axis를 갖는다. axis는 진행 방향의 단위 [X,Z]이며 승강기 등의 수평축이 없으면 null이다. `directionId`는 역 내부에서만 고유하다. physicalId는 모델 형상을 묶는 키여서 물리적 시설 번호와 다를 수 있다.
- `eligible`은 개발 모델이 관측 후보로 검토할 수 있다는 의미만 가진다. 실측·현행 운영·실제 안내 허가 값은 모두 false다. 이동 자체, 접근 방향, 다른 후보와의 구분, 층 변화, 기압이나 시간의 일치는 별도 검증해야 한다. 비어 있거나 충돌하는 정보는 승격하지 않는다. why에 보류 사유가 여럿이면 |로 연결된다.
- 관측하기 어려운 시설도 형상이 있으면 eligible=false로 남길 수 있다. 유효한 양끝을 등록할 수 없는 경우 excluded에 사유를 남긴다. 미등록 또는 제외 목록은 실제 시설의 부재를 뜻하지 않는다. 미등록 시설을 대신할 직선·상대 높이는 만들지 않는다.
- `--summary`의 records는 입력 레코드 수, directions는 모델상 방향 확인 레코드 수, eligible은 제약 검사 통과 수다. 개찰구 통로와 개찰구 묶음, 단차 묶음, 방향별 연결이 섞여 있으므로 이를 시설 수나 경로 구현률로 해석할 수 없다.

## 세 역

[mobile_links](../../mobile_links/load.mjs)의 원본 해시 20개와 기존 앱 파서·통합·접점 검사를 사용한다. 강남(st-0222)은 [app_stream](../../app_stream/anchors.mjs)과 동일한 논리로 등록된 네 방향의 승강기 관측 근거를 [landingView](../../link_evidence/view.mjs)에 통과시킨다. 이는 문 앞 두 점만 나타내고 통과선이나 승강기 내부 위치를 허가하지 않는다. 추정·시뮬레이션·미확인 방향 또는 양단 보행 지지가 부족하면 보류한다.

강남의 paid는 outside, line2, shinbundang 문자열이고 동대문역사문화공원(st-0205)·왕십리(st-0208)는 앱 boolean이다. 문자열의 참·거짓 변환을 쓰지 않는다. 강남은 [gate_context](../../gate_context/banks.mjs)와 같은 **보정 후 카탈로그**의 11묶음 36개 통로다. 각 방향에 10cm 이하 간격으로 실제 이동 엔진을 적용해 유료 구역이 정확히 한 번 바뀌고 목표 구역에 도달하는지 확인한다. 이 검사는 해당 통로의 가운데를 걷는 모형 검사다. 두 환승역은 app.compileStation의 개찰구 중심과 통로 축이 기준이며 복수 통로의 중앙 접근점만 확인한다. 근거 등급 schematic은 도식 구간임을 유지한다. 기존 스냅 좌표나 동선 중심을 실측 정답으로 지정하지 않는다.

## PC 1호선 102역

[station_system](../../station_system/source.mjs)의 소스 로더와 표면 엔진을 사용한다. 역별 walk.json·surface.bin·scene.bin의 결합 지문을 coverage.json과 대조하며, 장면과 표면의 원본 지문 불일치도 따로 보류한다. S-MAP 파일 보유 여부는 각 시설의 실측 증명과 별개다.

- 개찰구의 a·b는 보행하는 양끝이 아니라 경계의 가로선이다. 앱 경로 엔진과 같은 lane ±0.90m, 최근접 허용 0.34m를 적용한 유효 셀만 접근점으로 쓴다. 표면 엔진의 실제 이동과 유료 상태 변화를 양쪽에서 시험한다. 문이 아닌 경계벽과 입장 개찰구에 따라 달라지는 환승 구간은 boundaries에 분리한다.
- 계단·에스컬레이터의 유료 구역은 양방향 모두 통과한 개찰구 양측에서 출발해 유료 경계를 제외한 상호 연결 보행 셀로 전파한다. 어느 구역에도 닿지 않거나 양쪽이 겹치면 null로 보류한다. PC에서도 paid는 boolean이고 어느 개찰구를 이용했는지는 별도 상태다.
- 계단은 앱에서 주어진 양끝을 두 방향으로 시험한다. 에스컬레이터는 앱의 up/down만 한 방향으로 사용한다. manual 또는 미기재는 record-order로 남기고 방향을 허가하지 않는다. stairs 목록에 escalator로 기재된 세 건은 양방향 계단으로 해석하지 않는다. 앱의 실제 셀 층과 등록 층, 표시 층과 높이 부호도 검사한다. 단차의 끝이 같은 층이거나 선언된 층이 빠졌으면 보류한다. 양단 사이 직선 보행을 끝까지 성공시켜야 하며, 굽은 계단은 이 보수적 기준에서 탈락할 수 있다.
- 승강기는 [기존 lift_link 목록](../../lift_link/catalog.mjs)의 전체 공개 서비스에서 가상 폐쇄·미등록·층 충돌·미지지 항목을 제거한 실제 등록 방향만 취한다. 실시간 사용자의 도착역, 선택 경로, 정답 위치를 입력하지 않는다. 반대 서비스가 없으면 뒤집어 만들지 않는다.
- 2026-12-28에 대조한 station-guide/artifacts/line1/dec28/evidence-next/cross.json과 evidence.json을 기준으로 운행 또는 높이 충돌이 있는 항목을 추가로 보류한다. 서울역 2번 승강기의 모델 문 높이차 4.014m와 공시 6.100m가 달라 동일 양단의 역방향도 함께 보류한다. 창동 4호선 2층과 3층 사이 내부 4대는 서로 다른 공시의 호기 대응이 충돌한다. 신설동 2호선 9번 주변 외부 두 대는 보수 상태, 종로3가 5호선 B4·B5 사이는 높이 자료 충돌이 있다. 뒤 두 사례의 해당 기기는 공개 서비스 목록에 없어 excluded에 미등록 사유로 남긴다. 다른 노선의 같은 층 승강기까지 같은 설비로 간주하지 않는다. 이 보류는 수동 검토한 시점의 정책이며 실시간 가동 상태와 다를 수 있다.
