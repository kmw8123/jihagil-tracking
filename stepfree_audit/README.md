# 12월 24일 이동 경로 확인

[449건 대조 결과](STATUS.md) · [미이동 11건](../blocked_motion/) · [모델 실험](../recovery_map/) · [실측에 필요한 조건](../FIELD_ONLY.md)

앱의 27개 역에서 출구별 실제 등록점, 승강기 문 양쪽, 개찰선 양쪽과 승차면을 수집한다. 기존 단차 제한과 통행 방향, 개찰장벽을 유지한 채 연결 가능한 문들을 찾는다. 이후 계단 제한과 높이 범위를 포함한 원래 엔진에서 동일 역의 승강기 접근 경로를 같은 승차면에 적용한다. 열차의 인접역과 실제 급행 정차역을 따로 대조한다. 자동 탐색 결과로 메뉴를 발행하지 않는다.

- 서울역 3·4·5번에서 신촌 방향 3건과 온수역 1·3·6·7·8번에서 양 노선 양방향 20건을 추가했다. 새 경로마다 기존 메뉴와 구분된 엔진 검사, 개찰 1회, 이탈 복귀, 승차면 도착을 확인했다. 일반 이동은 변경하지 않았다.
- 대방 2·3번에서 서쪽 횡단부를 이용하는 12건은 별도 후보에 보존했다. 지상 높이 보간과 턱 검토가 남았다. 기존 보행면에서 재생된 후보 13건과 중복되지 않는다.
- 13건은 의정부 3번 3건, 창동 1·2번 8건, 신길 3번 2건이다. 보도 접근·공사·주차장 경계를 먼저 확인한다. [서울시 가동현황](https://data.seoul.go.kr/dataList/OA-15994/S/1/datasetView.do) 조회에서 신설동 9번 외부 두 장치는 보수 중, 창동 내부 2호기와 종로3가 5호선 지하 4~5층은 사용 가능으로 표시됐다. 시점별 기록이며 종로3가 구도면과 신규 문 위치 대조가 남았다.

## 재현

앱 원본은 로컬에 보존한다. 기준 대장은 앱 artifacts/line1/dec24/baseline.json이다. 최신 대장과 엔진의 모든 행은 동일 버전이어야 한다. PowerShell에서 다음을 실행한다.

```powershell
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
node stepfree_audit/probe.mjs ../station-guide | Set-Content -Encoding utf8 "$env:TEMP/jihagil-check.ndjson"
python -X utf8 stepfree_audit/report.py ../station-guide "$env:TEMP/jihagil-check.ndjson"
```

기존 지도와 물리 엔진 지문이 다르면 중단한다. 새 보고서를 생성할 때는 변경분을 검토한 뒤 마지막 명령에 --write를 추가한다. 보도 실측과 실제 통행은 별도 검증한다.
