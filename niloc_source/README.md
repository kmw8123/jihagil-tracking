# NILoc 단일 층 보행 훈련 자료

강남역에 바로 적용할 위치 정확도는 이 자료로 측정할 수 없다. 대학 건물과 사무실의 단일 층에서 휴대폰 관성 센서로 수평 이동을 추정할 때 쓰는 자료다. 공식 훈련 자료에서 검증·시험과 세션 이름이 다른 일반폰 보행 44개를 골랐다. [내부 분할 간 원본 검사](../niloc_radio/split.json)에서 신호의 출처가 겹친 학습 기록 두 개를 추가로 제외해 최종 42개를 사용했다. 공식 검증·시험 궤적은 열지 않아 그쪽과의 원본 중복 여부는 확인하지 않았다. 실내 고도·기압·층 전환·교통시설 이용·지하철역 현장 성능은 평가 범위 밖이다. 보행별 손·주머니·뛰기 주석도 확보하지 못했다.

## 실제 배포판

[저자 홈페이지](https://sachini.github.io/niloc)와 [CVPR 2022 논문](https://openaccess.thecvf.com/content/CVPR2022/papers/Herath_Neural_Inertial_Localization_CVPR_2022_paper.pdf#page=3)에 따르면 일반 스마트폰을 자유롭게 소지하고 별도 기기의 시각·관성 추적으로 기준 위치를 기록했다. University A에는 RoNIN과 겹치는 기록이 있어 제외했다. 홈페이지와 논문의 표본 수가 달라 이번 집계에는 실제 배포판을 사용했다.

| 건물 | ZIP의 HDF5 | 일반폰 | 훈련 목록 중 일반폰 | 검증·시험과 같은 보행 제외 | 최초 선별 | 출발 후 초 단위 위치 |
|---|---:|---:|---:|---:|---:|---:|
| [University B](https://www.dropbox.com/scl/fo/uux0twqk7gsgwdpljkahd/h/universityB.zip?dl=1&rlkey=0g8qi66jsl14ffbx6r7nfn3rx) | 88 | 43 | 30 | 4 | 26 | 14,475 |
| [Office C](https://www.dropbox.com/scl/fo/uux0twqk7gsgwdpljkahd/h/officeC.zip?dl=1&rlkey=0g8qi66jsl14ffbx6r7nfn3rx) | 59 | 27 | 21 | 3 | 18 | 10,782 |

[배포 설명서](https://www.dropbox.com/s/8m0x0yvhtbt86q1/README.txt?dl=0)에 따라 `_i`는 일반폰, `_t`는 기준 기기다. 공식 훈련 분할의 일반폰 기록에서 장치 접미사만 뗀 동일 건물·동일 세션이 검증 또는 시험 분할에 있으면 양쪽 모두 열지 않았다. 제외한 7개는 전부 기준 기기 버전이 다른 분할에 있던 경우다. 검증·시험 자료는 분할표와 파일 목록만 확인했다. 세션 이름이 달라도 참가자와 건물, 원본 자료는 겹칠 수 있다. 논문 기준 B에 3명, C에 1명이 참여했다.

저자가 연구 재현용으로 공개한 [공식 저장소](https://github.com/Sachini/niloc)에는 코드의 GPL-3.0 표시가 있다. 별도 Dropbox 자료의 재배포·상업 이용 조건은 공개 문서에서 확인하지 못했다. 로컬 연구 범위로 사용하고 원본 파일, 이름 목록, 무선 식별자와 정답 위치는 공유하지 않는다. 공개 자료를 사용한 연구물에는 Herath 외, *Neural Inertial Localization*, CVPR 2022를 인용한다.

## 재현

작업 디렉터리는 `jihagil-tracking`이다. Windows 기본 Python과 requests, numpy, scipy, h5py를 사용했다. 원자료와 파일명 목록은 `%LOCALAPPDATA%/Jihagil/niloc`에만 저장한다. 저장소에는 비식별 합계와 코드만 둔다.

```powershell
python -B -m unittest discover -s tests -p test_niloc_source.py -v
python -B -m niloc_source.source
python -B -m niloc_source.acquire
python -B -m niloc_source.audit --pilot
python -B -m niloc_source.acquire --all-train
python -B -m niloc_source.audit
```

1. 배포 ZIP의 중앙 디렉터리와 분할표 3개만 읽고 선택한 훈련 레코드의 오프셋을 로컬에 저장한다. HTTP 206과 요청 범위, ZIP 크기와 디렉터리 해시를 확인한다. 범위 요청을 지원하지 않거나 자료가 달라졌다면 중단한다.
2. 선택 목록 해시가 일치할 때만 두 건물의 첫 훈련 기록을 하나씩 받는다. 원본 ZIP은 저장하지 않는다. 필수 채널과 시각을 점검한 뒤 `--all-train`으로 나머지를 받는다. 이미 내려받은 파일은 CRC와 크기를 검사하고 건너뛴다. 전체 훈련 레코드의 압축 범위 합은 1,380,686,340바이트이며, 추출한 HDF5 합은 1,565,553,080바이트다. 목록 조회와 전송 헤더는 별도다.
3. [training.json](training.json)은 7시간 1분 20초 동안의 5,056,025행을 검사한 합계다. 기존 [tracking.motion](../tracking/motion.py)의 88열 입력창 50,537개가 모두 생성되었다. 이 수는 추적 성공률이나 독립 보행 수로 해석할 수 없다.

## 센서와 기준점 분리

```python
from niloc_source.walk import channels, training_labels
from tracking.motion import encode

signals = channels("universityB", 1)
features = encode(signals, 0.0)
labels = training_labels("universityB", 1)
```

- `channels`는 1부터 시작하는 훈련 파일 순번만 받는다. 기기 경과 초, 가속도(m/s²), 자이로(rad/s), AHRS를 반환한다. 기압은 빈 배열이다. 정답·기준기 자세·기존 RoNIN 추정·Wi-Fi는 입력으로 읽지 않는다. 원본은 저자가 200Hz로 동기화한 자료이며 원시 수신 지연이나 보간 방식까지 검증하지 못했다.
- `training_labels`는 `computed/aligned_pos`를 매 200번째 행에서 직접 읽어 시각과 X, Y를 반환한다. [저자 전처리](https://github.com/Sachini/niloc/blob/main/preprocess/real_data/distance_sample.py)는 이 필드에 미터당 픽셀 수를 곱한다. HDF5의 원단위는 미터다. 첫 행은 출발점으로만 사용한다. 시간 보간이나 균일 속도 재표본화는 하지 않았다.
- 회전벡터는 `w,x,y,z` 순의 기기에서 월드로 가는 회전으로 읽었다. 스칼라 부호를 양으로 맞춘 뒤 XYZ만 기존 코드로 넘긴다. 37개 기록에서 제공하는 중력을 월드로 회전해 수직 정렬을 확인했다. B의 7개에는 별도 중력값이 없다. 44개 기록의 가속도 벡터도 같은 방식으로 대조했으며 수직 성분 비율의 기록별 중앙값은 최소 0.928이었다. 이 검사로 자북과 도면 북쪽이 같다고 볼 수는 없다. 도면 방향을 보정할 때 검증·시험의 미래 좌표를 사용하지 않는다.
- 50ms마다 회전벡터 증분과 구간 양 끝 자이로의 평균을 비교했다. 505,578개 구간 중 23개에서 두 방법의 회전벡터 차이 크기가 30도를 넘었다. 세 축 중 최저 상관계수가 0.8 아래인 기록은 B 4개, C 2개다. 이는 회전 이상을 살펴볼 진단용 기준이며 원인을 확정하거나 기록을 제외하는 데 사용하지 않았다.
