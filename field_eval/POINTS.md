# 세 역의 사전답사 번호표

현장 조사자가 앱에 등록된 지점을 확인하고 직접 방문 순번을 지정하는 로컬 도구입니다. 이동 경로를 생성하거나 통행 여부를 판정하지 않습니다. 실측 전 인쇄물에는 **지도 기준 후보**라는 표시가 있습니다.

## 1. 전체 목록 만들기

저장소 루트에서 [원본 앱 지도](../stationmap/README.md)를 지정합니다. Python과 NumPy, SciPy가 필요합니다. 아래 출력 폴더는 예시입니다. 클라우드 동기화와 Git을 사용하지 않는 개인 폴더를 지정하세요. 이미 해당 역의 폴더가 있으면 파일을 덮어쓰지 않고 중단합니다.

```powershell
python -B -m field_eval.points --app C:\project\station-guide --station gangnam --out C:\private\catalog
python -B -m field_eval.points --app C:\project\station-guide --station ddp --out C:\private\catalog
python -B -m field_eval.points --app C:\project\station-guide --station wangsimni --out C:\private\catalog
```

역별 폴더에 `checkpoints.html`과 `nodes.json` 두 파일이 생깁니다. HTML은 한글 A4 인쇄와 오프라인 순번 선택에 사용합니다. JSON은 [현장 평가 도구](README.md)의 `--node-map` 입력입니다. 전체 목록의 번호는 유형별 조회 편의를 위한 번호입니다. 번호가 연속이어도 실제로 연결된 지점이라는 뜻은 없습니다.

| 역 | 앱 등록 지점 | 출입구 | 개찰구 안팎 지점 | 승강장 | 인쇄 면수 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 강남 | 69 | 12 | 0 | 4 | 7 |
| 동대문역사문화공원 | 118 | 14 | 10 | 6 | 10 |
| 왕십리 | 173 | 14 | 14 | 8 | 15 |

강남역의 개찰구 통로 10개는 앱의 시설 카탈로그에 있으며 좌표 평가용 등록 노드가 없습니다. 인쇄물 마지막 장에 번호를 비워 두고 통로 ID를 적었습니다. 이 통로를 평가하려면 독립적으로 지점을 측량해 [측량 모드](README.md)를 사용합니다. 근처 노드를 대신 넣지 않습니다. 두 환승역은 원본의 개찰구 연결과 유료 구역 표시에 따라 안팎을 구분합니다. 위 개수는 앱에 등록된 지점 수입니다. 물리적인 출입구·승강장 수나 해당 역의 구현율을 뜻하지 않습니다.

## 2. 현장에서 확인한 순서 지정하기

1. 브라우저에서 `checkpoints.html`을 열고 **인쇄**를 누릅니다. 답사하면서 위치, 층, 표지, 같은 이름의 다른 지점을 대조합니다. 구분하기 힘든 지점은 기록 대상으로 확정하지 않습니다.
2. 확인한 지점만 실제로 방문할 순서대로 **선택**합니다. 재방문은 **또 선택**을 누릅니다. **마지막 취소**로 한 단계 되돌릴 수 있습니다. 출발과 도착을 포함해 두 번 이상 선택하면 **방문 순번 CSV 저장**이 활성화됩니다. 브라우저를 닫거나 새로고침하기 전에 개인 폴더에 저장합니다. 페이지에는 자동 저장이나 외부 전송 기능이 없습니다.
3. 위 CSV를 `--order`로 지정하고 새 폴더에 출력합니다. CSV는 UTF-8이며 첫 줄이 `station,visit,node_id`입니다. 각 행은 역 ID, 1부터 시작하는 방문 순번, 앱 노드 ID 순입니다. 순번 중복·누락, 다른 역, 미등록 ID는 거부합니다. 사람 이름이나 개인정보를 입력할 필요가 없습니다.

```powershell
python -B -m field_eval.points --app C:\project\station-guide --station gangnam --order C:\private\gangnam-order.csv --out C:\private\day01
```

## 3. 측정과 평가

**순번**은 몇 번째 방문인지 나타냅니다. **번호**는 [측정 앱](../recorder/README.md)에서 표시할 지점 번호입니다. 순번표를 다시 생성하면 처음 방문한 지점부터 1번, 2번 순으로 새 번호가 할당됩니다. 재방문은 먼저 부여한 번호를 유지합니다. 예를 들어 동일한 장소로 돌아오면 방문 순번 1·2·3에 대해 지점 번호는 1·2·1입니다. 이때 앱의 자동 번호 증가를 끄고 각 지점 번호를 입력합니다.

측정 중 사용한 인쇄물과 **같은 폴더에 있는 `nodes.json`**으로 평가합니다. 사전답사 전체 목록과 방문 순번표의 번호가 다를 수 있습니다. 실제 누락한 지점이나 중복 표시 여부는 계획표와 ZIP을 별도 대조합니다. 순번과 기록의 일치를 자동으로 판정하지 않습니다.

```powershell
python -B -m field_eval --app C:\project\station-guide --station gangnam --node-map C:\private\day01\gangnam\nodes.json C:\private\walk.zip
```

## 검증

아래 명령은 세 역의 **전체 목록**을 모두 생성한 상위 폴더에서 사용합니다. 실제 앱 노드와 평가 파일의 일치, 번호 누락·중복, 재방문, 개찰구 분리, 파일 덮어쓰기 방지를 검사합니다. 원본 좌표, 측정 ZIP, 개인 방문 순서는 필요하지 않습니다.

```powershell
python -B -m field_eval.check_points --app C:\project\station-guide --out C:\private\catalog
```
