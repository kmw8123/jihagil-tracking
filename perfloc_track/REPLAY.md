# 회전·기압 및 관성 검증 재현

## 원본 없이 집계 확인

저장소 루트에서 Python 3.12로 실행한다. 의존 소스 해시, 모형의 수치 구조, 분모와 결측, 짝지은 성공·실패 변화, 공개된 기존 결과를 대조한다. 원본에서 측정값을 새로 계산하는 절차는 아래에 따로 있다.

```powershell
python -B -O -S -m perfloc_source.verify
python -B -O -S -m perfloc_track.verify
python -B -O -S -m perfloc_track.check_arrival
python -B -O -S -m perfloc_track.check_lift
```

## 실측 기록으로 계산

[연구 환경](../REPRODUCE.md), [PerfLoc 원본 준비](../perfloc_source/README.md), [IPIN 보행 캐시](../route_transfer/), [AICOS 원본과 활동 분할](../vertical_modes/)을 사용한다. 모델 적합에는 NumPy 2.5.1과 scikit-learn 1.8.0, 수치 계산에는 SciPy 1.17.1을 썼다. 프로젝트의 훈련 자료와 검증 자료만 읽는다. 별도 보관한 Pixel의 파일 목록과 측정·정답을 열 필요가 없다.

```powershell
$env:PYTHONUTF8='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
python -B -m perfloc_source.reference --fetch
python -B -m perfloc_track.raw
python -B -m perfloc_track.horizontal
python -B -m perfloc_track.score
python -B -m perfloc_track.direction
python -B -m perfloc_track.transfer
python -B -m perfloc_track.learn
python -B -m perfloc_track.endpoints
python -B -m perfloc_track.coherence
python -B -m perfloc_track.lift_replay
python -B -m perfloc_track.lift_eval
python -B -m perfloc_track.coast_eval
python -B -m perfloc_track.lift_holdout
```

- 위 명령은 소스와 결과를 비교할 수 있도록 별도 작업 사본에서 실행한다. 처음 설치할 때 NIST 메타데이터가 없으면 [공식 준비 절차](../perfloc_source/README.md#확보와-재검증)를 먼저 실행한다. 네 기기 원본은 보관 폴더의 Four_Phones.zip 한 개다.
- `raw`는 기기와 활동별 파일을 저장소 밖의 `%LOCALAPPDATA%/Jihagil/perfloc-dev01`에 만들고 읽을 때마다 해시를 확인한다. 수신 시각·가속도·자이로·기압·자기장·회전벡터만 보존한다. 24개 파일에 센서 행 7,348,778개, 압축된 수치 배열 90,893,739바이트다. LG의 AS3에서 204회, AS6에서 135회 수신 시각이 뒤로 갔다. 직전 시각을 최솟값으로 설정해 각각 최대 274ms와 280ms 늦췄다. 다른 기기의 시계와 맞추거나 순서를 뒤섞지 않았다.
- `marks`는 출발 시 첫 표식 하나만 전달한다. 경로 끝 시각과 이후 표식, 시나리오 설명, 직전 표식 번호는 예측기가 읽지 않는다. AS3의 한 표식은 네 기기 사이에 시간 간격 차이가 크게 나지만 삭제하지 않았다. 일반 보행 비교에서는 동작 전환 지점과 특수 동작 기간 전체를 제외한다.
- `transfer`와 `coherence`는 IPIN의 동일한 고정 위치 후보, 무선 지문 지도, 층별 높이 및 기존 표시 설정을 사용한다. 과거 채점표의 모든 점수가 일치해야 새 채점표를 저장한다. `learn`이 수치 모델 파일과 훈련 기록을 다시 쓰므로 검증만 할 때는 이 단계를 생략한다. 서로 다른 수치 라이브러리 버전에서 재학습하면 파일 해시가 바뀔 수 있다.
- `lift_eval`은 AICOS-HAR 원본 ZIP, 고정 분할표와 검증 목록을 필요로 한다. 하나의 활동을 동시에 기록한 휴대폰이 여러 대면 기존 연구와 동일한 한 대만 평가한다. 이 단계에는 기압 파일 내용과 시험 참가자의 센서 기록을 사용하지 않는다. 마지막 명령은 고정된 검증 결과와 코드의 해시를 확인한 뒤 이전 연구의 시험 참가자 21명 기록을 별도로 회귀 검사한다. 기존 고정 목록을 덮어쓰지 않는다.
- `JIHAGIL_DATA`를 지정하지 않으면 기존 외부 캐시 경로를 사용한다. 공개 가능한 코드와 집계, IPIN 훈련에서 만든 숫자 트리만 공유한다. AI Hub 원본, 기기별 센서 행, 개별 시간·위치, 비공개 신호 지도는 저장소에 넣지 않는다.

## 회귀 검사

```powershell
python -B -m unittest discover -s tests -p 'test_perfloc*.py'
```

역방향 회전, 기압 결측, 가짜 평지 회전, 도중 끊긴 센서, 기압이 튄 경우, 방향 변경 시각과 늦은 입력, 센서 기록 중간 절단, 미확정 포함 분모를 확인한다. 기존 시험에 포함된 동선은 새 시험으로 재사용하지 않는다.
