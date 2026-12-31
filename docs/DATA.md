# 지하길 수집 데이터 실습

휴대폰 없이 합성 보행 3건으로 ZIP 생성, 학습·검증·시험 분리, 입력과 라벨 변환을 확인할 수 있다. 가상 건물마다 속도와 회전·높이 변화가 다르다. 실제 역사와 실제 좌표는 사용하지 않는다. 이 예제로 계산한 점수는 현장 정확도로 해석할 수 없다.

## 1. 원본 없이 변환하기

프로젝트 루트에서 Python과 NumPy가 설치된 환경을 사용한다. 아래 명령은 PowerShell과 일반 터미널에서 동일하다. 출력 폴더가 이미 사용 중이면 새 이름을 지정한다.

```sh
python -B -X utf8 demo_data.py demo_data
python -B -X utf8 -m recorder.trajectory demo_data/raw --manifest demo_data/sessions.csv --out demo_preview
python -B -X utf8 -m unittest recorder.trajectory.test_trajectory -q
```

`demo_data/raw`에 각각 60초 길이의 ZIP 세 개가 생성된다. 각 보행에는 출발, 잠깐 정지, 재출발, 90도 회전, 높이 변화, 감속이 들어 있다. 모의 위치 좌표는 위경도 0도 근처에서 만들었다. 변환 결과는 `demo_preview/report.json`의 `errors`가 빈 배열이고, 유효한 2초 창이 각 58개씩 총 174개면 정상이다. 마지막 창은 종료 시각의 카메라 관측이 없어 라벨에서 빠진다.

## 2. 두 CSV의 용도

학습 예제에서는 `demo_data/manifest.csv`를 지정한다. `file`은 **해당 CSV를 저장한 폴더 기준** 상대 경로다.

```csv
file,alias,site,split
raw/demo-train.zip,demo-train,demo-a,train
raw/demo-val.zip,demo-val,demo-b,val
raw/demo-test.zip,demo-test,demo-c,test
```

변환기 `python -m recorder.trajectory`의 `--manifest`에는 `demo_data/sessions.csv`를 지정한다. 이 파일의 열은 `session_id,station_id,split`이다. 세션을 찾을 때 ZIP 안의 `session.json`에 있는 `session_id`를 사용한다. 예제에서는 이 값과 `alias`를 같게 만들었다.

합성 ZIP에는 `synthetic=true`가 들어 있다. 변환기는 합성 자료의 센서와 라벨을 만들지만 실측용 학습 목록과 `iter_sessions`에서는 제외한다. 데모로 학습 절차를 점검할 때도 이 표시를 보존한다. 아래 코드는 데모가 변환된 상태에서 입력과 목표값을 따로 읽는 예다.

```python
from pathlib import Path
import numpy as np

session = Path("demo_preview/session-demo-train")
with np.load(session/"inputs.npz", allow_pickle=False) as x, np.load(
    session/"labels.npz", allow_pickle=False
) as y:
    keep = y["valid"]
    imu = x["imu"][keep]
    horizontal_m = np.linalg.norm(y["delta_m"][keep, :2], axis=1)
    print(imu.shape, horizontal_m.shape)  # (58, 100, 6) (58,)
```

각 입력은 50Hz로 2초 동안 수집한 가속도 3축과 각속도 3축이다. 시작 시각을 1초씩 옮기므로 이웃한 창에는 중복 표본이 있다. `horizontal_m`은 창 양 끝점 사이의 수평 거리다. 회전 구간에서는 실제로 걸은 길이보다 짧을 수 있다.

## 3. 팀원 기록으로 바꾸기

1. 개인 PC의 동기화되지 않는 폴더에 ZIP을 보관한다. 파일명과 `alias`에는 식별 가능한 이름·메일 대신 임의 코드를 쓴다. ZIP 한 개에 보행 한 건씩 배치한다.
2. ZIP 안의 필수 파일은 `session.json`, `imu.csv`, `pose.csv`, `location.csv`다. 앱이 내보낸 `jihagil.walk.v2` 형식과 측정·수신 시각을 그대로 보존한다. 위치 정보가 없는 경우 `location.csv`는 머리글만 있어도 된다.
3. 같은 역과 연결된 환승 공간은 하나의 `site`로 묶는다. 동일한 건물의 모든 기록을 한 분할에만 배정한다. 긴 기록을 여러 창으로 나눠 학습과 시험에 동시에 넣으면 시험 결과가 부풀려진다. 설정과 모델 선택은 검증 자료로 마치고, 시험 자료는 마지막 평가에만 쓴다.
4. 변환 보고서에서 `errors`, `warnings`, `windows`, `pose_time_coverage`, `baro_input_fraction`을 확인한다. 마지막 값은 중첩 창의 모든 표본 중 유효하게 수신된 기압 입력 비율이다. Android는 측정 후 1초, iOS는 측정 후 4초 이내이면서 수신 후 1.5초 이내인 기압을 쓴다. 유효한 `baro_valid`에서만 측정 후 경과 시간 `baro_age_s`와 수신 지연 `baro_delay_s`를 해석한다.
5. 모델에는 그 시점까지 받은 센서 정보만 넣는다. 원본 위치 관측은 `location_recv_ns`가 현재 시각 이하일 때 사용할 수 있다. 카메라 궤적과 `labels.npz`의 변위·신뢰도·지도 좌표는 오프라인 감독 또는 검증에만 쓴다. 한 기기의 카메라와 IMU로 만든 라벨에는 서로 연관된 오차가 남는다. 절대 위치와 층 정확도는 독립 기준점이 있는 보행으로 따로 검증한다.

원본 ZIP, 실제 명단, 변환 결과와 보고서에는 위치와 기기 기록, 로컬 경로가 포함될 수 있다. Git에 올릴 때에는 코드와 합성 예제만 선택한다.
