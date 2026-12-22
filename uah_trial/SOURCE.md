# IPIN 2016 알칼라대(UAH) 자료와 채점 기준

[공식 자료](https://doi.org/10.5281/zenodo.2791530)는 Jimenez Ruiz, Mendoza-Silva, Montoliu, Seco, Torres-Sospedra의 *Datasets and Supporting Materials for the IPIN 2016 Competition Track 3 (Smartphone-based, off-site)* v1.0이다. [Zenodo 메타데이터](https://zenodo.org/api/records/2791530)에 명시된 이용 조건은 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)이다. [확보 코드](../history_rank/ipin16_source.py)는 원본 ZIP을 변경하지 않고 보관한다. 아래 내용은 배포 문서와 MATLAB 소스, 논문에서 정리했다. 시험 측정값과 정답 본문, 참가자 결과를 열지 않았다.

## 장소와 분할

[주최 측 안내서 1·3쪽](https://indoorloc.uji.es/ipin2016track3/files/Track3_LogfileDescription_and_SupplementaryMaterial.pdf#page=3)에 따르면 UAH는 스페인 알칼라대 공대 동쪽 구역으로 건물 번호는 20, 층은 0~3이다. [2017년 대회 논문 3절](https://www.mdpi.com/1424-8220/18/2/487)에 등장하는 CAR·UJITI·UJIUB는 2016년과 겹치며 UAH는 2017년 평가 대상에서 빠졌다.

[2016년 논문 표 1·2](https://www.mdpi.com/1424-8220/17/3/557)에 근거해 훈련은 경로 1·2·4의 갤럭시 S3·S4 기록 6개로 한정한다. 아래 번호는 논문에서 확인한 구분이며 추론 입력에서 제외한다.

| 평가 경로 | S3 기록 번호 | S4 기록 번호 | 방문 층 수 | 기록당 기준점 |
|---|---|---|---:|---:|
| 3 | 03 | 07 | 4 | 65 |
| 5 | 08 | 05 | 3 | 42 |

서로 다른 동선은 2개이고 기기별 기록은 4개다. 논문상 총 214개 기준점에서 기록별 시작점을 하나씩 쓰면 210개가 예상된다. 실제 분모는 채점 시 대조한다. 배포본 `Track3_TechnicalAnnex.pdf` 2쪽은 손에 들고 화면을 보거나 팔을 흔들며 걷는 조건을 설명한다. 주머니·달리기·국내 지하철 성능으로 일반화할 수 없다.

## 센서와 지도

- 배포본 `02-Supplementary_Materials/ReadLogFile2016.m` 52~71행 및 기술 부록 4~5쪽을 기준으로 한다. 세미콜론으로 나눈 태그가 0번 열이다. 공통 시계는 1번 앱 수신 시각(초)이다. 2번 센서 시각은 별도 기준이다. 훈련용 POSI는 2번에 순번, 3~6번에 위도·경도·층·건물 번호를 둔다.
- ACCE(m/s²), GYRO(rad/s), MAGN(µT)은 3~5번, PRES(mbar)는 3번, AHRS 회전벡터 xyz는 6~8번이다. GNSS 위도·경도는 3~4번, 정확도(m)는 7번이다. WIFI의 BSSID와 RSS(dBm)는 4·5번이다. 주파수 열은 없다. 이 형식은 [2017년 배포본](https://doi.org/10.5281/zenodo.2823924)의 `ReadLogFile2017.m`과 공통이다. 2017년 파서에 추가된 BLE4가 2016년에도 있다고 가정하지 않는다.
- 도면을 사용할 때는 층별 JPG 4장과 `.cal`의 WGS84 중심 픽셀 위도·경도, 북쪽으로 맞추는 반시계 회전각, 픽셀 축척을 함께 적용한다. 이미지에서 아래로 증가하는 세로축은 북쪽을 양수로 변환할 때 반전한다. 정합 검사는 훈련 기준점만 쓴다.

## 시각과 좌표 순서

배포본 `03-Evaluation/evaluate2016.m` 53~61행은 `GT/GT_evaluation_logfile_NN.csv`를 헤더 없는 **경과 초, 위도, 경도, 층, 건물** 순으로 출력한다. 1부터 시작하는 MATLAB 참조 행 번호에서 1을 빼고 2로 나눈 값이 앱 시작 기준 초다. 2017년 `evaluate2017.m` 53~57행도 동일하다. 기술 부록 6쪽의 참가자 제출 양식은 경도를 먼저 적지만, 배포용 정답 순서는 실제 출력 코드 및 `harvesineDistance.m` 6~8행의 위도 우선 계산을 따른다.

지하길은 출발점 한 곳만 제공하고 이후 정답은 예측을 고정한 뒤 읽는다. 각 기준 시각 이하의 마지막 추정값을 사용하고 0.501초 초과·미확정은 실패에 포함한다. 층 일치와 수평 3m·5m 이내를 집계한다. 대회는 짧은 제출의 마지막 위치를 반복하고 층 오류에 15m, 건물 오류에 50m를 더한 거리의 75백분위수를 구한다. 두 평가 점수를 구분한다.
