# IPIN 2018 다층 보행 평가 준비

프랑스 낭트의 Atlantis le Centre 쇼핑몰에서 수집한 스마트폰 기록이다. 같은 도시에서 앞서 분석한 기차역 기록과 장소가 다르다. [공식 데이터와 인용 정책](https://doi.org/10.5281/zenodo.2823964), [대회 기술 문서](https://competition.ipin-conference.org/fileadmin/assets/Previous_competition/2018/IPIN2018_CallForCompetition_v2.1.pdf#page=8)를 참고했다. 출처는 Torres-Sospedra 외, *Datasets and Supporting Materials for the IPIN 2018 Competition Track 3 (Smartphone-based, off-site)*, Zenodo, CC BY 4.0이다.

| 분할 | 파일 | 다층 기록 | 위치·층 기준점 | GNSS 포함 | 가속도·자이로·기압·회전벡터 포함 |
|---|---:|---:|---:|---:|---:|
| 훈련 | 22 | 6 | 321 | 18 | 22 |
| 검증 | 15 | 4 | 192 | 12 | 15 |

두 분할 모두 층 표시는 −1, 0, 1이다. 파일 내용이 같은 훈련·검증 기록은 없지만 사람과 동선의 중복 여부까지 검증하지는 못했다. 검증에는 공식 설명상 기준점이 드물고 일부가 대회장 바깥인 특수 기록 2개가 포함된다. 실제 기준점에서만 채점하고 별도로 제외한 표본이 있으면 분모와 함께 명시한다.

**최종 시험은 아직 채점하지 않았다.** 개발 파서는 ZIP 목차에서 최종 시험 1개와 공식 정답 CSV의 이름만 확인한다. 주최 측 설명상 평가 지점은 99개다. 시험 센서, 정답, 참가자 결과, 시험 경로 그림을 열지 않았다. 공식 평가와 대체 평가 폴더는 한 시험을 채점하는 두 방법이다. 두 개의 별도 시험으로 세지 않는다. 모델·설정·평가 기준 동결 후에만 별도 채점 절차로 처리한다.

## 사용법

Python 3.11 이상과 NumPy를 사용한다. 저장소 바깥의 비공개 캐시를 `JIHAGIL_DATA`에 지정한 다음 프로젝트 루트에서 실행한다.

```sh
python -B -m heldout_sources.check
python -B -m heldout_sources.ipin2018
```

두 번째 명령은 원본 파일이 없으면 공식 ZIP(81,310,838바이트)을 받아 SHA-256을 확인하고 훈련·검증 파일만 변환한다. 저장 위치는 `JIHAGIL_DATA/heldout_sources/2018/{train,validation}`이다. 원본, 좌표, 개별 측정값은 공개 저장소 밖에 보관한다.

```python
from heldout_sources.ipin2018 import read_local

for name, data in read_local("validation"):
    refs = data.pop("POSI")  # 별도 채점에만 사용
    # 추론 함수에는 data와 사전 약속한 출발 정보만 전달
```

첫 열은 앱 수신 시각(초)이다. `ACCE`·`GYRO`는 이어서 기기 3축, `PRES`는 hPa, `GNSS`는 위도·경도·수평 정확도, `POSI`는 기준 위도·경도·층이다. `AHRS`는 실제 기록의 헤더에 따라 회전벡터 x·y·z만 읽는다. 회전벡터 제곱합이 1.003 이상이거나 유한하지 않은 값은 제외한다. Wi-Fi에 주파수가 없어 2022년용 채널 모델을 그대로 적용할 수 없다. 파서는 무선장치 식별값을 따로 읽거나 저장하지 않는다.

## 다른 후보의 중복 점검

- [2021](https://doi.org/10.5281/zenodo.5948678)과 [2023](https://doi.org/10.5281/zenodo.8362205)은 기존 연구 문서에 최종 시험을 평가한 기록이 있다.
- [2024](https://doi.org/10.5281/zenodo.13931119)는 [2023 기술 문서](https://evaal.aaloa.org/files/2023/Track-3_TA-2023-v2.pdf#page=6)와 [2024 기술 문서](https://competition.ipin-conference.org/fileadmin/2024/IPIN2024_Track03_TechnicalAnnex_V01.pdf#page=6)에서 같은 박물관과 동일한 훈련 구성을 확인했다. 두 공개 ZIP의 훈련 54개, 검증 4개를 비교한 결과 **58개 모두 SHA-256이 일치했다.** 최종 시험이 같은지는 열어 확인하지 않았다. 별개의 건물·신규 훈련으로 집계하지 않는다.
- [2026](https://doi.org/10.5281/zenodo.23037701)은 공개 설명에서 2025 수집 자료 재사용을 명시했다. 새 장소 검증에서 제외한다.
