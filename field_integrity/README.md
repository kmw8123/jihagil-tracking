# 새 현장 기록의 센서 시각과 중복 검사

지하길 기록기의 ZIP을 **한 묶음으로** 검사한다. 검사만 실행하거나, 통과한 묶음을 기존 현장 채점기에 바로 넘길 수 있다. 이 디렉터리의 수치는 합성 신호로 검사 동작을 확인한 결과다. 위치 오차, 층 정확도, 실제 지하철역에서의 성능은 측정하지 않았다.

## 새 기록에 적용하기

저장소 루트에서 기존 지하길 연구용 Python 환경을 사용한다. 아래 파일명은 예시다. 한 역할의 ZIP이 여러 개라면 같은 옵션을 반복한다. 중복 검사는 한 번에 제출한 파일 사이에서만 작동한다. 훈련·검증 기록과 참조·평가 기록을 분리해 보관하고, 검사할 때는 대조할 역할을 모두 한 명령에 넣는다.

```powershell
python -B -m field_integrity --train train.zip --validation validation.zip --evaluate walk.zip
python -B -m field_integrity --magnetic --reference reference.zip --evaluate walk.zip
```

채점하려면 앱 소스, 역, 지점 표를 지정한다. 훈련·검증 파일은 중복과 수집 품질 대조에만 쓰며, 채점기에 전달하지 않는다. 일반 채점은 `field_eval.score.run`을 호출한다. 자기장 보정 채점은 `magnetic_visits.field.aggregate`에 참조 보행과 평가 보행을 별도로 전달한다. 전체 묶음의 검사와 채점에 같은 메모리 사본을 쓴다.

```powershell
python -B -m field_integrity --app ../station-guide --station gangnam --node-map nodes.json --train train.zip --validation validation.zip --evaluate walk.zip
python -B -m field_integrity --app ../station-guide --station gangnam --survey survey.json --magnetic --reference reference.zip --evaluate walk.zip
```

일반 채점에는 `--tracker hybrid`도 가능하다. 두 방식 모두 지도 노드 표와 독립 측량 표 중 하나를 사용한다. 표 형식은 [현장 채점 안내](../field_eval/README.md)를 참고한다. 검사기는 최초 지점의 시각으로 기존 모델의 시간 격자를 맞춘다. 이후 지점과 휴대·동작 분류는 검사에 사용하지 않는다. 기존 채점기는 추론이 끝난 뒤 표식별로 평가한다.

학습 코드에서는 `checked`를 호출한 직후 반환된 ZIP 사본을 기존 센서 로더에 넘긴다. 파일 전체가 메모리에 들어가므로 큰 대조 묶음은 먼저 검사 전용 명령으로 확인한다.

```python
from field_integrity import checked
from recorder.bridge import load_signals

files, report = checked({"train": train_paths, "validation": val_paths, "evaluate": eval_paths})
training_streams = [load_signals(f) for f in files["train"]]
```

종료 코드 0은 수집 기준 통과, 1은 묶음 보류, 2는 입력 또는 실행 오류다. 보류 시 Python에서는 `Rejected.report`에 이유가 들어 있다. 승인 여부가 위치 성공 또는 실패를 뜻하지 않는다. 보류된 파일이나 불리한 시점만 빼고 점수를 내지 않는다. 동일한 조건으로 재수집하거나 별도의 저주파 평가 계획을 먼저 정하고 모집 수, 보류 수와 이유를 함께 기록한다. 새 명령으로 실행할 때만 검사가 적용되며 기존 연구 결과는 유지된다.

## 판정 기준

- 기록기의 측정 시각과 수신 시각을 각각 읽는다. 기존 전처리의 채널별 전달 지연 상한을 먼저 적용한다. 추적기의 시각 격자에서 그때까지 도착한 가장 최근 값을 선택한 뒤, **조회 시각에서 측정 시각을 뺀 값**도 유효시간 이내인지 나노초 단위로 확인한다. 한 슬롯이라도 기존 코드에서 사용 가능했던 값이 이 한도를 넘으면 묶음을 보류한다. `expired_*`는 슬롯 수다. 준비 구간이나 겹치는 압력 창도 세므로 구간 수와 다를 수 있다.
- 유효시간은 관성·회전벡터 160ms, 자기장 계산용 가속도 200ms, 자기장 250ms, 기압 1.2초다. GPS는 기존 로더의 전달 지연 한도만 적용한다. 위치 품질과 멀티패스, WiFi·BLE 수집 상태까지 검증하지 않는다.
- 기본 모델은 반초에 25번 조회하고 두 관성 채널이 함께 유효한 슬롯이 70%를 넘어야 한다. `receipt_imu_ticks`는 기존 수신 시각 기준, `fresh_imu_ticks`는 측정 시각도 확인한 구간 수다. `fresh_pair_ticks`는 자기장용 열 번 조회 중 다섯 번 이상 가속도·자기장을 함께 사용할 수 있었던 구간이다. 벡터 크기와 중력축 적합성은 원래 특징 추출기가 별도로 확인한다.
- **이번 연구용 수집 조건**으로 매 반초 구간 (시작, 끝]에 가속도와 자이로 각각 최소 18개를 요구한다. `under_rate_ticks`는 실제 측정 수가 이 기준에 미달한 구간이다. `late_imu_ticks`는 측정 수는 충분하나 끝까지 도착한 수가 미달한 구간이다. `protocol_imu_ticks`는 관성 시각과 두 표본 수 조건을 모두 충족한 구간이다. 자기장 결합이 가능한 구간에서도 서로 다른 자기장 측정이 5개 미만이면 `sparse_field_ticks`로 보류한다. 해당 센서 자체가 없는 경우는 기존 채점기의 결측 처리에 맡긴다. 이 수집 조건은 저주파 데이터의 일반적인 유효성이나 위치 추적에 필요한 최소 측정률을 입증하지 않는다.
- 세션명 중복과 별개로 지연 필터를 적용하기 전 각 관성 채널의 첫 측정 기준 상대 시각과 XYZ 전체를 순서대로 해시한다. 두 채널 지문이 모두 같으면 `duplicate_imu`다. 세션명, 수신 시각, 지점, 휴대 방식, 선택 센서가 바뀌어도 대조할 수 있다. 채널이 없으면 결측으로 보류한다. 일부 구간을 잘라낸 사본, 값 자체가 바뀐 기록, 같은 사람이 다시 걸은 기록은 이 검사만으로 식별할 수 없다. 지문, 좌표, 개인 기록명은 집계에 저장하지 않는다.

## 합성 회귀 검사

```powershell
python -B -m field_integrity.reproduce
python -B -m unittest discover -s tests -p test_field_integrity.py -v
```

기존 합성 ZIP 생성기로 만든 동일한 보행에 수신 지연 또는 간격 변경만 적용했다. 총 18개 반초 구간을 검토했다.

| 합성 조건 | 기존 IMU 유효 | 측정 시각도 유효한 IMU | 측정 수 미달 | 측정 수 충분·도착 수 미달 | 자기장 결합 시간 조건 충족 |
|---|---:|---:|---:|---:|---:|
| 50Hz 즉시 수신 | 18 | 18 | 0 | 0 | 18 |
| 50Hz 관성·자기장 490ms 지연 | 18 | 0 | 0 | 18 | 0 |
| 10Hz 즉시 수신 | 18 | 18 | 18 | 0 | 18 |
| 50Hz 자기장만 490ms 지연 | 18 | 18 | 0 | 0 | 0 |

기존 자기장 참조 로더는 이름만 바꾼 복제본을 차단했지만 첫 가속도 수신 시각까지 1ms 바꾼 복제본을 통과시켰다. 새 검사는 둘 다 차단하고 독립 생성본은 통과시켰다. [합성 집계](synthetic.json)의 `source`는 이 폴더 기준 상대경로와 LF로 통일한 코드의 SHA-256을 담는다. 재현 명령은 기존 JSON과 새 계산을 대조하며 결과가 달라지면 덮어쓰지 않는다. 테스트에서 두 채점기의 입출력 경계를 대역으로 확인했고, 실측 파일·앱 지도·학습 가중치는 열지 않았다.
