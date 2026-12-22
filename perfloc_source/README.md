# NIST PerfLoc 외부 평가 자료 준비

미국 국립표준기술연구소(NIST)의 [PerfLoc 자료 설명](https://www.nist.gov/ctl/pscr/perfloc-data)에서 **Google Pixel XL 추가 훈련 자료 한 묶음을 지하길의 미사용 외부 평가용으로 따로 보관**했다. 공식 분할명과 지하길에서 부여한 역할이 다르다. Pixel ZIP은 파일 전체의 크기와 SHA-256만 확인했다. 내부 목록, 센서 기록, 통과 시각과 위치 정답은 열지 않았다. 아직 측정한 정확도는 없다.

추가 훈련용 네 기기 기록은 [별도 개발 자료](DEVELOPMENT.md)로 구분했다. 이 문서에서 미사용 상태로 설명한 대상은 Pixel XL이다.

## 확보와 재검증

Python 3.11 이상에서 별도 패키지 없이 저장소 루트에서 실행한다. 기본 저장소는 프로젝트 밖의 `../station-guide/research/tracking-95-cache/perfloc01`이다. `JIHAGIL_DATA`가 지정되어 있으면 그 아래의 `perfloc01`을 쓴다.

```powershell
python -B -m perfloc_source.stage
python -B -m perfloc_source.stage --verify
```

첫 명령은 [NIST 공개 메타데이터](https://data.nist.gov/rmm/records/mds2-3145)의 DOI, 버전 1.0.1, 공개 상태, 이용 조건 링크, 파일 경로, 크기, SHA-256을 고정값과 대조한다. 아래 두 ZIP만 받아 검증한다. 기존 파일이 다르면 덮어쓰지 않고 중단한다. 두 번째 명령은 네트워크 없이 기존 파일을 확인한다.

| 외부 저장 파일 | 바이트 | NIST가 공개한 SHA-256 |
|---|---:|---|
| [Google_Pixel_XL.zip](https://data.nist.gov/od/ds/mds2-3145/Google_Pixel_XL.zip) | 72,494,677 | `07fa7b63c9b24d765b9a5e2e882c509bd622785e869fd5e21d7488a41309febd` |
| [Protocol_Buffers.zip](https://data.nist.gov/od/ds/mds2-3145/Protocol_Buffers.zip) | 7,168 | `f15164706ffeffa9fa7ab0eddcbc8ee1a93b6d1bde6cf20b463658884a0a4514` |

메타데이터 원문은 `mds2-3145.json`, 로컬 검증 목록은 `SHA256SUMS`에 둔다. 메타데이터 응답 자체의 해시는 처음 받은 내용을 기준으로 한다. ZIP 두 개의 해시는 NIST가 게시한 값이다.

## 검증할 수 있는 범위

NIST 설명에 따르면 한 사람이 왼손에 휴대폰을 들었다. AS4는 계단, AS5는 엘리베이터로 오르내린 기록이다. 두 조건은 승하차 전후 몇 걸음을 제외하면 각각 한 종류의 이동에 집중했다. AS1~3에는 일반 보행과 뒷걸음질·옆걸음·기어가기 구간이 있다. AS6은 카트, AS7은 기기 자세 측정이므로 일반 보행과 분리한다. 이 자료로 주머니, 달리기, 에스컬레이터, 국내 지하철에서의 성능을 입증할 수 없다.

위치 기준은 지점별 통과 시각과 동·북 방향 좌표 및 고도(m)다. 연속 센서 시계열과 기준점별 위치를 구분한다. 같은 위치에서 두 번 누른 경우도 있으므로 정지나 방향 전환 기록을 좌표 중복만으로 지우지 않는다. **실제 층 번호와 고도 사이에 독립적인 대응 근거가 있어야 층 정확도를 계산할 수 있다.** 근거가 없으면 높이 변화·방향과 수평 오차만 별도로 보고한다. 이 경우 같은 층·수평 5m 이내 목표의 평가 분모에 섞지 않는다.

[사용 설명서](https://www.nist.gov/ctl/pscr/perfloc-user-guide)는 안드로이드 기기에서 설치된 센서를 조사해 기록한 과정을 설명한다. 공개 스키마에는 센서 종류와 여러 측정값을 담을 수 있으며 메타데이터에 초기 평균 기압 항목이 있다. Pixel의 실제 연속 기압, 가속도, 자이로, 자기장, 회전벡터 유무와 수신 주기는 개봉 전에는 확정할 수 없다. Pixel XL 추가 자료 설명에는 Wi-Fi, 이동통신, GPS가 명시되지 않는다. 팔에 네 대를 함께 부착한 별도 원본 자료의 채널을 Pixel에서도 쓸 수 있다고 가정하지 않는다. 공식 대회 시험 자료에는 위치 정답이 제공되지 않아 받지 않았다.

## 정답 누출 방지

1. 개발·튜닝·훈련에 Pixel 자료를 사용하지 않는다. 최초 개봉 전에 모델과 가중치, 시작 위치 제공 여부, 센서 부족 처리, 좌표계, 채점 규칙을 고정한다. 실제 센서나 정답을 확인한 뒤 설정을 바꾸면 그 기록은 이후 회귀 검사용으로 분류한다.
2. 공개 형식 정의만 별도로 확인했다. `.pbs`는 길이 정보가 앞에 붙은 Protocol Buffers 메시지의 연속이다. `SensorReading.timestamp`와 `DotReading.timestamp`는 밀리초, 내부 `SensorEvent.timestamp`는 나노초다. 시간 원점을 임의로 같게 두지 않는다. 앱 수신 시각을 기준으로 그때까지의 센서값만 쓴다.
3. **센서 파일 자체의 `SensorReading.last_dot_nr` 필드에도 직전 기준점 번호가 들어간다.** 추론 입력에는 수신 시각과 허용한 센서 이벤트만 넘긴다. 기준점 번호, 일련번호, 경로명, 시나리오 설명, 종료 시각, 정답표, 출발 이후 통과 시각은 분리한다. 정답으로 지도나 경로의 방향을 복원해 추론에 넘기지 않는다.
4. 독립적으로 예측을 완료한 뒤 채점기만 `DotReading.dot_nr`의 순번을 시나리오 기준점과 연결한다. 사전에 제공한 시작점만 제외하고 나머지 기준점에서 수평 3m·5m, 확인 가능한 경우에만 층 일치와 두 조건의 동시 성공률을 집계한다. 미확정·누락은 실패에 포함한다. 지점 사이에 임의로 정답을 보간하지 않는다.

## 출처와 이용 조건

National Institute of Standards and Technology (NIST), [Smartphone Data for Development of Indoor Localization Apps](https://doi.org/10.18434/mds2-3145), version 1.0.1. [NIST 이용 조건](https://www.nist.gov/open/license)의 일반 데이터 항목에 따라 출처를 명시하고, 수정본을 배포할 때는 변경 내역과 날짜 및 NIST가 안내하는 고지문을 포함한다. 이번 단계에서는 원본과 형식 정의를 변경하거나 재배포하지 않았다.
