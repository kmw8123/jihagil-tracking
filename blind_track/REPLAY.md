# 처음 보는 보행에서 같은 기준으로 채점하기

[사전 계획](PLAN.md)과 [등록 파일](protocol.json)에 사용한 입력과 라이브러리 버전, 소스 지문을 남겼다. 기존 경로의 개발 번호가 없는 기록에 위치를 출력하려고 입력 단계를 분리했다. 센서 신호를 수신 시각 순으로 재생하는 오프라인 시험이다. 휴대폰 자체의 연산 시간, 배터리 및 실제 스캔 빈도는 검증하지 않았다.

## 어느 코드가 무엇을 하는가

- [2017년 외부 건물](portable17.py)은 세 건물의 훈련 기록에서 자기장·무선 신호 지도와 통로를 다시 구성한다. 출발점이 가장 가까운 건물을 사용한다. 자이로가 없을 때의 기존 분류기와 새 층 전환 처리를 유지한다.
- [2018년 휴대폰 조건](phone18.py)은 Wi-Fi·BLE 스캔 행을 읽지 않는다. GPS와 관성 센서, 회전벡터, 자기장, 기압 그리고 현장 훈련 지도를 사용한다.
- [2018년 무선 포함](research18.py)은 [GPS 오차와 신호 후보](lower18.py), [보행 이력과 보정 후보](upper18.py)를 계산한다. 신호를 받지 못했을 때와 비교해 위치를 갱신한다. [비교 실험](forecast.py)에서 서울 두 역 모델의 위치 후보 채점만 비활성화한다. 다른 단계가 서울 신호를 포함해 학습한 가중치는 유지한다.
- [예측 저장](forecast.py) 경로에는 출발점 한 행만 전달한다. [정답 채점](score.py)은 모든 예측의 해시가 먼저 확정되어야 한다. [채점 함수](grade.py)는 표시할 수 없었던 시각도 분모에 포함한다.

## 코드와 집계 수치만 검증

저장소 최상위 폴더에서 실행한다. 센서 자료, 지도, 가중치가 없어도 파이썬 표준 라이브러리만으로 검증할 수 있다.

```sh
python -B -S -O -m blind_track.audit.check
```

이 명령은 사전 등록한 코드의 해시, 각 집단의 합계와 오답 분해, 서울 점수 비교의 연결을 확인한다. 완전한 재채점에는 원본이 필요하다.

## 학습 파일을 보유한 연구자

공동 연구자는 [원본 이용 절차](../aihub71420/STATION_METHOD.md), [IPIN 2017](../heldout_sources/IPIN2017.md), [IPIN 2018](../heldout_sources/README.md), [모델 학습 과정](../route_transfer/MODEL.md)을 참고한다. 원본과 모델 파일은 저장소에 포함되지 않는다. Windows에서는 JIHAGIL_DATA에 원본 캐시와 로컬 훈련 지도를 두고 LOCALAPPDATA 아래 Jihagil에 학습 결과를 둔다. 각 파일의 상대 이름과 해시는 등록 파일에 있다. 해시가 다르면 동일한 가중치로 재현했다고 볼 수 없다.

개발 기록을 재생하는 검사는 환경변수 JIHAGIL_PORTABLE17_PARITY와 JIHAGIL_CHECK_PHONE18을 각각 1로 설정한다. OpenBLAS, MKL, OpenMP의 계산 스레드는 각 1개로 제한했다.

```sh
python -B -m unittest tests.test_blind_grade tests.test_blind_protocol tests.test_blind_portable17 tests.test_blind_phone18 tests.test_blind_upper18
python -B -m blind_track.check18
```

예측과 채점은 처음 등록한 상태를 보존하기 위해 기존 결과를 덮어쓰지 않는다. 재현한다면 결과를 넣기 전 커밋 36a8a54를 별도 작업 폴더에서 사용하고 보관된 예측이 없는 별도 로컬 캐시를 지정한다. 최초 등록용 guard는 다시 실행하지 않는다. 아래 두 명령을 순서대로 실행한다.

```sh
python -B -m blind_track.forecast
python -B -m blind_track.score
```

원래 시험 환경에서만 아래 검사를 추가로 실행했다. 별도 정답 파일 파서와 시각별 반복문으로 두 조건의 3m·5m·층 및 미확정 수를 재계산하고 지문과 집계를 대조한다.

```sh
python -B -m blind_track.audit.confirm
```

## 사용 자료

한국지능정보사회진흥원(NIA)의 인공지능 학습용 데이터 구축 사업 결과물인 [AI Hub 71420 실내 측위를 위한 융합데이터셋 구축](https://aihub.or.kr/aihubdata/data/view.do?aihubDataSe=data&currMenu=11&dataSetSn=71420&topMenu=)의 서울 2호선 강남역과 동대문역사문화공원역 무선 측정 자료를 사용했다. 원본 보호를 위해 지점별 신호·무선 식별자·개별 궤적은 공유하지 않는다.

[Jimenez Ruiz 외, IPIN 2017 Track 3](https://doi.org/10.5281/zenodo.2823924) 및 [Torres-Sospedra 외, IPIN 2018 Track 3](https://doi.org/10.5281/zenodo.2823964)의 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 기록에서 센서를 추출하고 앱 시각을 정렬해 지하길 기준으로 다시 계산했다. 대회가 발표한 참가자 점수와는 평가 단위가 다르다.
