# IPIN 2020 Track 3 · 스페인 UJI 도서관

[공식 배포처](https://zenodo.org/records/4314992)와 [대회 측의 장소 설명](https://competition.ipin-conference.org/fileadmin/assets/Previous_competition/2020/Presentation/t3-2020-track.pdf)에 있는 실내 다층 위치추적 자료다. 2022년과 2025년의 첫 훈련 파일 위치와 대조해 서로 다른 건물임을 확인했다. 이전 tracking-90 연구 기록에는 2020년 자료의 공개 설명과 파일 목록 확인만 기록되어 있었다.

## 실제로 확보한 입력

| 공식 분할 | 파일 수 | 가속도·자이로·기압·위치 정답 보유 | 유효 GNSS가 있는 파일 | POSI 지점 | 여러 층을 방문한 파일 |
|---|---:|---:|---:|---:|---:|
| 훈련 | 78 | 78 | 76 | 1,308 | 2 |
| 검증 | 13 | 13 | 13 | 112 | 3 |

훈련과 검증에서 확인된 층은 모두 1~5층이다. 두 분할에 동일한 파일 해시가 없었다. 파일 수는 독립된 사용자 수와 다르다. 같은 건물의 경로 반복 측정이 있고 훈련용 층간 경로 수도 적다. 한 건물에 보정한 추적기를 다른 사람이나 한국 지하철에 적용할 때 성능이 유지되는지는 별도 검증이 필요하다.

공식 ZIP 목록에서 독립 평가 경로 한 개와 별도 정답 CSV 한 개를 확인했다. 배포 문서의 평가점은 82개이고 지하길의 출발점 제외 규칙을 적용하면 81개가 예상된다. 자료 준비 과정에서 해당 평가 기록과 정답 CSV의 본문을 읽지 않았다. 공개 MATLAB 평가 스크립트에서 시각과 열 순서를 확인하고 모의 자료로 파서를 점검했다. 지도는 ZIP 안의 `02-Supplementary_Materials/Calibration Floormaps - Raster/`에 있는 층별 PNG 5장과 보정점 CSV를 사용할 수 있다. 자료 준비 함수는 지도를 자동으로 벽이나 통행 공간으로 변환하지 않는다.

## 실행

저장소 루트 기준으로 다음과 같이 실행한다. 원본, 전처리 결과와 분할 기록은 저장소 밖에 남는다. 이미 받은 원본은 해시를 확인하고 재사용한다.

```powershell
$env:JIHAGIL_DATA='../station-guide/research/tracking-95-cache'
$env:JIHAGIL_SITE='2020'
python -B -m discovery.ipin2020
python -B -m discovery.check
```

`tracking.source.read_local("train")`과 `tracking.source.read_local("validation")`으로 읽는다. 표본별로 ACCE, GYRO, PRES, GNSS, POSI의 5개 배열이 있다. 센서 입력에서는 POSI를 분리하고 시작 지점·층 외의 정답은 학습 라벨과 채점에만 쓴다. GNSS가 비어 있으면 해당 채널의 행 수가 0이다. 측정 시각은 앱 경과 초다.

- 원본은 `$JIHAGIL_DATA/2020_IPIN_Competition_Track03.zip`이다. SHA-256은 `d8d15b51e440eb53b86e575fa809bd8acde7521cee4af77851201dfe9e714411`이다.
- 전처리 결과는 `$JIHAGIL_DATA/2020/{train,validation}/`의 NPZ 파일이다. 같은 연도 폴더 아래 `splits.json`과 `development_counts.json`이 있다.
- [로더](ipin2020.py)의 `archive()`와 `split_members(z.namelist())`는 패키지와 분할 명단을 반환한다. 모델과 설정을 고정한 후 별도 채점 단계에서만 `scoring_refs(z, n)`을 호출한다. 원 평가 스크립트가 사용하는 기준시각에 맞춰 밀리초를 경과 초로 바꾸고 시간·위도·경도·층 순서로 반환한다.
- [검사](check.py)는 실제 훈련·검증 91개 파일의 배열 크기·유한값·시간 순서·층을 모두 확인한다. 채점 형식 검사는 임의로 구성한 배열만 읽는다.

## 인용과 재사용

Torres-Sospedra, Quezada-Gaibor, Jiménez, Pérez-Navarro, Seco의 [IPIN 2020 Competition Track 3 데이터](https://doi.org/10.5281/zenodo.4314992)와 Potortì 외의 [Off-Line Evaluation of Indoor Positioning Systems in Different Scenarios](https://doi.org/10.1109/JSEN.2021.3083149)를 인용한다. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)으로 배포된 원본에서 일부 센서와 정답 행을 추려 로컬 배열로 변환했다. 이 문서의 표는 전처리 후 자체 집계다.
