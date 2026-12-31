# 공개 IPIN 자료로 관성 모델 학습 입력 만들기

[변환기](../inertial/import_ipin.py)는 IPIN Track 3의 공개 ZIP 세 개에서 **공식 훈련 보행 183건**을 읽는다. 여러 기록이 같은 사용자나 경로에 대응할 수 있으므로 183명이 걸었다는 의미는 아니다. 국내 지하철 실측이나 독립 검증·시험 자료로 쓰지 않는다.

## 제공된 학습 구간 사용하기

~~~sh
python -m pip install -r requirements-train.txt
python train.py --suite imu --out runs/imu
~~~

위 방법은 [출처와 가공 조건](../benchmarks/field/README.md)에 적힌 세 연도의 자료를 가공한 [연도별 NPZ](../benchmarks/imu)를 사용한다. 상대 변위와 길이·방향 손실에 필요한 구간을 저장했으며 위치 원점이나 개인 정보는 포함하지 않는다. [복원 코드](../inertial/assemble.py)는 구간 순서대로 217열의 행렬과 경계·목표·훈련 정규화 통계를 복원한다. 원래 학습 파일의 배열 7개를 전부 비교했다.

## 출처와 파일 준비

센서 전처리까지 바꾸려면 아래의 원본 파일이 필요하다. 자동으로 받고 해시까지 확인하려면 저장소 밖에 새 폴더를 지정한다. 네트워크를 쓰지 않는 변환기와 다운로드 명령은 분리되어 있다.

~~~sh
python datasets.py ipin --set imu --out ../ipin-zip
~~~


표의 DOI에서 각 연도의 ZIP을 받아 같은 비공개 폴더에 둔다. 파일명과 압축 상태는 그대로 유지한다. 세 자료 모두 Zenodo에 공개된 *Datasets and Supporting Materials for the IPIN Competition Track 3 (Smartphone-based, off-site)* 시리즈이며 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)이다. 결과를 공유할 때 사용한 버전의 DOI와 저자, 아래의 변환 사항을 함께 명시한다.

| 출처 | 원본 파일 | 크기(바이트) | 훈련 기록 |
| --- | --- | ---: | ---: |
| [A. R. Jiménez Ruiz 외, IPIN 2018](https://doi.org/10.5281/zenodo.2823964) | 2018_IPIN_Competition_Track03.zip | 81,310,838 | 22 |
| [J. Torres-Sospedra 외, IPIN 2022](https://doi.org/10.5281/zenodo.7612915) | 2022_IPIN_Competition_Track03.zip | 444,265,064 | 89 |
| [J. Torres-Sospedra 외, IPIN 2025](https://doi.org/10.5281/zenodo.17087349) | 2025_IPIN_Competition_Track03.zip | 148,299,059 | 72 |

원본 ZIP 합계는 약 674MB이고 변환 결과에 약 450MB가 추가로 필요하다. 별도 다운로드나 네트워크 접근이 없는 스크립트다. 원본과 변환된 좌표 자료는 저장소 밖에 두고 Git에 올리지 않는다.

## 실행 순서

Python 3.10 이상과 NumPy를 사용한다. 저장소 최상위에서 다음 명령을 실행한다. 예시는 Windows PowerShell 경로다. 다른 운영체제에서는 두 인수의 경로만 바꾼다.

~~~powershell
python -B inertial/import_ipin.py --archives "C:/private/ipin-zip" --out "C:/private/ipin-train"
~~~

--archives에는 ZIP 세 개가 있는 폴더를, --out에는 아직 존재하지 않는 새 디렉터리 경로를 지정한다. 기존 경로는 덮어쓰지 않는다. 연도별로 verified가 출력되고 종료 코드가 0이면 출력 루트를 관성 모델 학습에 사용한다.

~~~text
ipin-train/
  2018/train-000.npz … train-021.npz
  2022/train-000.npz … train-088.npz
  2025/train-000.npz … train-071.npz
~~~

## 어떤 파일과 열을 사용하나

각 ZIP 최상위에는 확장자를 뺀 ZIP 이름의 폴더가 있다. 그 아래 다음 하위 경로의 .txt만 골라 전체 경로를 사전순으로 정렬한 뒤 연도별로 0부터 번호를 붙인다. 검증·시험·채점·지도·부록 내용은 열지 않는다. 2025년에는 별도의 훈련지도 안내문도 있어 파일명에 Training이 포함되는지만 확인하면 한 건이 추가된다.

| 연도 | 훈련 폴더 |
| --- | --- |
| 2018 | 01-Logfiles/01 - Training/ |
| 2022 | 01 Logfiles/01 IPIN2022_T3_TrainingData (training)/ |
| 2025 | 01 Logfiles/01 - Training/ |

원본의 세미콜론 구분 행에서 태그를 0번 열로 센다. 모든 행렬의 첫 열은 앱 수신 시각(초)이다. 기기의 다른 시계로 기록된 2번 열은 사용하지 않는다. 수신 시각이 같은 행은 원래 순서를 유지한다. 배열은 float64이고, 센서가 없으면 0행 배열을 유지한다. 센서별 시각이나 행 수가 서로 다르므로 행 번호만으로 다른 센서를 연결하면 안 된다.

| 배열 | 원본 열 | 시각 뒤의 값 | 자료가 존재하는 기록 수 |
| --- | --- | --- | ---: |
| ACCE | 1, 3, 4, 5 | 기기 가속도 3축 | 183 |
| GYRO | 1, 3, 4, 5 | 기기 각속도 3축 | 183 |
| PRES | 1, 3 | 기압 hPa | 141 |
| POSI | 1, 3, 4, 5 | 기준점의 위도·경도·층 | 183 |
| GNSS | 1, 3, 4, 7 | 수신 위치의 위도·경도·수평 정확도 | 122 |
| AHRS | 1, 6, 7, 8 | 회전벡터 x·y·z | 179 |

유한한 수치만 남긴다. 기압이 0 이하이거나 GNSS 정확도가 0 이하인 행, 위도와 경도 범위를 벗어난 GNSS 행은 제외한다. 2018년 AHRS에 한해 회전벡터 제곱합 1.003 이상은 제외한다. 2022년과 2025년에는 원래 별도 저장했던 AHRS를 같은 파일 안의 AHRS 키에 넣는다. Wi-Fi 및 BLE 식별자는 저장하지 않는다.

POSI는 기준점을 통과한 시각의 희소한 정답이다. 알려진 출발점을 제외한 POSI 위치는 훈련 목표 또는 평가에만 사용한다. 추론 입력에 다음 기준점이나 이후의 관측이 들어가면 실제 위치 추적 정확도를 평가할 수 없다. 이 세 건물을 학습에 쓰면 검증과 최종 시험은 세 곳과 겹치지 않는 별도 건물에 둔다.

## 검증 방법

변환기는 ZIP의 SHA-256을 먼저 대조한다. 아래는 기존 실험에 사용한 ZIP을 직접 확인한 값이다.

| 연도 | SHA-256 |
| --- | --- |
| 2018 | 328f7f547ec2fe9aa6cebdbb83c1f300e131be861ffeb081441d54e9a864d4be |
| 2022 | 9da6177ad77fd9cbc97c7cb499e94c7cd673251d3697ff02c189446a90def183 |
| 2025 | 120049c79f0e75bb8de5cb01ce50e299b7b0c29e5b75bad7d88655bd167f2d77 |

각 연도의 원본 버전과 개수를 확인한 다음 변환한 행렬의 수치도 기존 연구용 캐시에서 얻은 SHA-256과 대조한다. 파일 번호 순서대로 ACCE, GYRO, PRES, POSI, GNSS, AHRS 각 행렬의 행 수를 8바이트 리틀엔디언 정수로 넣고 행렬 전체를 리틀엔디언 float64 행 우선 순서로 이어서 계산한다. NPZ의 파일 속성이나 압축 방식은 이 검산에 영향을 주지 않는다. 모든 검사를 통과한 뒤에만 최종 폴더가 생긴다.

변환기 작성 시 공식 ZIP 세 개를 다시 읽고 NPZ 형식으로 메모리에 저장해 다시 연 뒤 기존 훈련 캐시와 대조했다. 183건에 해당하는 1,098개 행렬 모두 크기, 자료형, 값이 일치했다. 이 검사는 학습 입력의 일치 여부만 보여준다.
