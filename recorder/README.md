# 지하길 측정 · Android

**[Wi-Fi 기록 동의와 두 파일 저장 방법](WIFI.md)**

`kr.jihagil.recorder` 1.3.0은 전경에서 센서 신호와 수동 기준점 시각을 기록하는 독립 앱입니다. Android 8.0(API 26) 이상에서 동작하도록 빌드합니다. 기존 길안내 앱이나 모델을 바꾸지 않습니다. 기본 센서 ZIP을 기기에 저장하며 Wi-Fi 수집에 동의한 경우 같은 세션의 Wi-Fi ZIP을 별도로 저장할 수 있습니다. 위치 추론, 정확도 표시, 자동 전송 기능은 없습니다.

[자기장 참조 보행과 평가 보행을 역 지도에서 비교하는 방법](../magnetic_visits/FIELD.md)을 확인할 수 있습니다.

## 현장 측정

1. 먼저 지도에서 확인 가능한 지점의 **번호, 위치, 층**을 별도 표로 확정합니다. 예를 들어 출입구 경계, 개찰구 중앙, 계단을 밟기 직전, 계단을 다 올라선 바닥, 승강장의 정해진 지점입니다. 왕복에서 같은 기준점은 같은 번호를 씁니다. 휴대폰이나 사람이 바뀌어도 같은 기준을 사용합니다.
2. **휴대 방식**과 **이동 상태**를 선택합니다. 자기장을 수집하려면 **자기장도 기록하기 (3축)**을 켭니다. 이 항목은 새 측정마다 꺼져 있습니다. 자세를 수집하려면 **휴대폰 방향도 기록하기 (회전벡터)**를 켭니다. 위성 위치 좌표가 필요할 때만 **GPS도 함께 기록하기**를 켜고 정확한 위치 사용을 허용합니다. Wi-Fi를 측정할 때는 **Wi-Fi 신호도 기록하기**를 선택하고 안내를 확인한 뒤 이번 측정에 동의합니다. GPS는 독립적으로 선택할 수 있습니다. 자기장이나 회전벡터만 켜면 위치 권한을 요청하지 않습니다. 권한을 거절하거나 센서가 없거나 신호가 없어도 나머지 센서는 기록됩니다. 측정 중에 센서 선택은 바꿀 수 없습니다.
3. 다음 기준점의 번호(1–999999)와 종류를 고르고 **측정 시작**을 누릅니다. 신호 수신 상태와 표본 수를 확인합니다. 첫 지점도 직접 표시합니다. 앱을 켜기만 하면 측정이 시작되지 않습니다.
4. 지점을 지나며 **기준점 표시** 또는 **음량 낮춤 키**를 한 번 누릅니다. 입력 직후 350ms 동안 중복을 억제합니다. 자동 번호 증가를 켜면 번호가 1씩 올라갑니다. 종류는 자동 변경되지 않습니다. 휴대 방식과 이동 상태는 측정 도중 바꿀 수 있습니다.
5. 주머니에 넣을 때는 다음 번호, 자동 증가, 일반 지점, 휴대 방식을 먼저 설정한 다음 **주머니 터치 잠금**을 누릅니다. 전경을 유지한 채 음량 낮춤 키로 표시합니다. 잠금 버튼을 길게 누르면 해제됩니다. 이 잠금은 앱 내부 버튼만 숨깁니다. 화면을 끄거나 다른 앱으로 전환하면 자동 종료됩니다. 사용할 기기의 주머니 터치 방지 기능이 화면을 끄는지 짧은 구간에서 확인합니다. 정지 상태에서 기기를 조작하고, 뛰기 실험은 허용된 안전한 환경에서 따로 진행합니다.
6. 마지막 지점을 표시하고 **측정 종료 → 기록 내보내기 (.zip)** 를 누릅니다. 시스템 선택기에서 기기의 **다운로드** 폴더를 선택합니다. 내보내기를 취소해도 원본은 유지됩니다. Wi-Fi를 선택했다면 **Wi-Fi 기록 따로 저장 (.zip)**으로 별도 ZIP도 저장합니다. 필요한 ZIP을 확인한 뒤 **기기 안 기록 지우기**로 앱 내부 기록만 지우면 새 측정을 시작할 수 있습니다. 이전 세션은 자동 덮어쓰지 않습니다.

앱에는 위치 권한과 Wi-Fi 상태 조회·스캔 요청 권한이 있습니다. 카메라, 마이크, 인터넷 통신, 백그라운드 위치 권한은 요청하지 않습니다. 앱 내부 저장소는 자동 백업에서 제외됩니다. 명시적으로 내보낸 ZIP은 별도의 **암호화되지 않은 파일**입니다. 시스템 선택기에서 클라우드 공급자를 고르면 해당 서비스로 복사될 수 있습니다. ZIP에는 좌표와 이동 패턴이 포함될 수 있으므로 동기화 폴더, Git, 공개 데이터셋, 실험 대시보드에 원본을 올리지 않습니다. 협업용 공개 자료에는 동의·비식별화 검토를 거친 통계만 사용합니다.

## 데이터 형식

센서 ZIP 최상위의 기본 구성은 UTF-8 CSV 6개와 `meta.json`입니다. 새 판독기는 세 버전을 모두 읽습니다. 기존 세션은 앱 업데이트 후에도 원래 형식으로 내보낼 수 있습니다. 1.0 판독기는 v1, 1.1 판독기는 v1·v2까지 지원합니다.

| 자기장 | 회전벡터 | 형식 | 추가 CSV |
| --- | --- | --- | --- |
| 끔 | 끔 | `jihagil.recorder.v1` | 없음 |
| 끔 | 켬 | `jihagil.recorder.v2` | `rotation.csv` |
| 켬 | 끔 | `jihagil.recorder.v3` | `magnetic.csv` |
| 켬 | 켬 | `jihagil.recorder.v3` | `magnetic.csv`, `rotation.csv` |

자기장을 끄면 해당 센서 리스너를 등록하지 않으며 자기장 CSV와 메타데이터 항목을 만들지 않습니다. 켰는데 기기에 센서가 없으면 `magnetic.csv`는 머리글만 있는 상태로 두고 `channels.magnetic.state`에 `ABSENT`를 남깁니다. GPS 사용 여부는 형식 선택과 무관합니다.

모든 시각은 [Android 단조 시계](https://developer.android.com/reference/android/os/SystemClock#elapsedRealtimeNanos()) 기준의 측정 시작 후 나노초입니다. `t_ns`는 센서 측정 시각 또는 사람이 입력한 시각, `recv_ns`는 앱이 해당 센서 콜백을 받은 시각입니다. 두 시각 모두 같은 시작값을 뺍니다. 절대 날짜와 기기 식별자를 기록하지 않습니다.

| 파일 | 열 | 용도 |
| --- | --- | --- |
| acc.csv | t_ns, recv_ns, x, y, z, accuracy | 중력 포함 기기 좌표계 가속도, m/s². 50Hz 요청 |
| gyro.csv | t_ns, recv_ns, x, y, z, accuracy | 기기 좌표계 각속도, rad/s. 50Hz 요청 |
| rotation.csv (v2 또는 선택한 v3) | t_ns, recv_ns, x, y, z, accuracy | Android 회전벡터 앞 세 성분, 단위 없음. 50Hz 요청 |
| magnetic.csv (v3) | t_ns, recv_ns, x, y, z, accuracy | 기기 좌표계의 보정된 자기장 3축, µT. 50Hz 요청 |
| baro.csv | t_ns, recv_ns, pressure_pa, accuracy | 기압 Pa. 기기 hPa에 100을 곱함. 10Hz 요청 |
| gps.csv | t_ns, recv_ns, latitude, longitude, accuracy_m | GPS 제공자 위·경도(도), 수평 오차 반경(m). 1초 간격 요청 |
| labels.csv | t_ns, point_id, kind | 기준점 번호와 종류. 채점 전용 |
| modes.csv | t_ns, carry, motion | 최초 상태와 변경 시각. 조건별 집계 전용 |
| meta.json | schema, session, clock, complete, duration_ns, stop, channels | 임의 세션 ID, 종료 이유와 채널별 상태·품질 통계 |

[Android의 TYPE_MAGNETIC_FIELD](https://developer.android.com/develop/sensors-and-location/sensors/sensors_position)에서 받은 보정된 x·y·z 성분을 그대로 보존합니다. 앱에서 회전, 평활화, 위치 환산을 하지 않습니다. 보정 전 센서나 별도 기기 편향은 수집하지 않습니다. 지하 구조물과 휴대폰 주변 금속에 따라 같은 위치에서도 측정치가 달라질 수 있습니다.

[TYPE_ROTATION_VECTOR](https://developer.android.com/reference/android/hardware/SensorEvent#values)의 앞 세 성분은 회전축 단위벡터에 회전각 절반의 사인값을 곱한 값입니다. 방위각이나 사용자의 보행 방향을 직접 의미하지 않습니다. 네 번째 성분과 선택적 방위 오차는 기록하지 않습니다. `accuracy`는 `SensorEvent.accuracy`입니다. 다른 기종의 회전 센서로 대체하지 않으며 [자세 자료 전처리](../compass/prepare.py)와 같이 세 성분의 제곱합이 1.003 이상인 값은 거릅니다.

기기 기본 방향 기준으로 +x는 화면 오른쪽, +y는 화면 위, +z는 화면 바깥입니다. 화면 회전에 맞춰 축을 바꾸지 않습니다. 센서 `accuracy`는 Android의 원래 정수 플래그입니다. 0은 신뢰 어려움, 1·2·3은 낮음·보통·높음이며 음수 등 다른 값도 보존합니다. 자세한 의미는 [SensorEvent](https://developer.android.com/reference/android/hardware/SensorEvent), [기압 센서](https://developer.android.com/develop/sensors-and-location/sensors/sensors_environment), [Location](https://developer.android.com/reference/android/location/Location)에서 확인할 수 있습니다.

요청 주기와 실제 샘플 간격은 다를 수 있습니다. 각 센서의 `state`는 WAIT(수신 대기), ON(수신 이력 있음), DISABLED(해제), NO_PERMISSION(권한 없음), ABSENT(없음), FAILED(등록 실패) 중 하나입니다. 누락 구간은 빈 채로 둡니다. 수신 전에는 헤더만 존재합니다. `rejected`는 잘못된 값·시각 역전·중복 시각으로 거른 수이며 하드웨어에서 빠진 표본 수를 뜻하지 않습니다. `max_gap_ns`는 해당 채널에서 관찰된 두 표본 사이의 최장 간격입니다. 시작·끝 결측은 첫 행과 `last_ns`, `duration_ns`를 함께 확인합니다. 전경 이탈로 자동 종료한 기록은 `stop=background`입니다. `complete=false`면 무결성 검사와 학습용 읽기가 차단됩니다.

## 로컬 확인과 모델 연결

프로젝트 루트에서 Python 3.10 이상과 NumPy를 사용합니다. 아래 파일 경로는 동기화 밖의 로컬 ZIP으로 바꿉니다.

```powershell
python -B recorder/recording.py C:\research-private\session.zip
```

이 명령은 파일 구조, 헤더, 단조 시각, 값 범위, 표본 수와 종료 상태를 검사하고 좌표 없이 요약합니다. 정상 종료가 확인된 기록이라도 필요한 실제 신호·기준점이 충분한지는 별도로 검토합니다.

```python
from pathlib import Path
from recorder.bridge import load_signals
from tracking.motion import encode

path = Path(r"C:\research-private\session.zip")
streams = load_signals(path)
features = encode(streams, t0=0.0)  # 앱의 측정 시작 시각을 공통 원점으로 사용

# 회전벡터를 사용하는 연구에서만 별도로 활성화합니다.
rotation = load_signals(path, include_rotation=True)["AHRS"]

# 자기장 기반 추적 실험에서만 5열 MAGN을 요청합니다.
from signal_match.features import magnetic
import numpy as np

with_field = load_signals(path, include_magnetic=True)
mag = with_field["MAGN"]
if len(mag) and len(with_field["ACCE"]):
    last = min(mag[-1, 0], with_field["ACCE"][-1, 0])
    ticks = np.arange(0.5, last + 1.e-9, 0.5)
    if len(ticks):
        values, usable = magnetic(ticks, with_field["ACCE"], mag)
```

기본 호출에는 자기장이 들어가지 않습니다. `include_magnetic=True`를 지정하면 [자기장 특징 추출기](../signal_match/features.py)와 [회전 보상기](../field_turn/inertial.py)가 사용하는 `MAGN`을 추가합니다. 열 순서는 **수신 시각(초), 센서 측정 시각(초), x, y, z**이며 단위는 µT입니다. 두 시각은 측정 시작을 기준으로 합니다. 수신 전에 값을 사용하는 일이 없도록 첫 열로 정렬합니다. v1·v2나 자기장 미수신 시 모양이 `(0, 5)`인 배열을 반환합니다. 수신 지연이 기본 0.5초를 초과하면 모델 입력에서 제외합니다. `load_signals(path, include_magnetic=True, max_age_s={"MAGN": 0.25})`로 조절할 수 있습니다. 센서 품질 플래그는 `iter_inputs(path, include_magnetic=True)`로 읽습니다. 두 선택 인수를 함께 지정하면 회전벡터와 자기장을 동시에 읽습니다.

기본 호출은 기존 4개 채널만 반환합니다. `include_rotation=True`를 주면 `AHRS` 배열의 열은 수신 시각(초), x, y, z 순서입니다. 수신 지연 상한은 기본 0.5초입니다. v1이나 신호가 없는 v2는 크기 `(0, 4)`의 빈 배열을 반환합니다. 표본 간격이 긴 곳에 값을 채우지 않습니다. 회전벡터의 품질 플래그도 읽으려면 `iter_inputs(path, include_rotation=True)`를 사용합니다.

`load_signals`는 센서 CSV만 읽습니다. 첫 열은 각 표본을 앱에서 **수신한 초**이며 측정 버튼을 누른 때가 0입니다. 첫 신호 전의 공백도 유지됩니다. ACCE와 GYRO는 [초, x, y, z], PRES는 [초, hPa], GNSS는 [초, 위도, 경도, 수평 오차 반경(m)] 순서의 float64 배열입니다. 누락된 채널은 열 수를 유지하는 빈 배열입니다. 압력 단위가 ZIP의 Pa에서 모델용 hPa로 바뀝니다. MAGN 이외의 채널에서 측정 시각은 지연 검사에만 씁니다. 수신 지연의 기본 상한은 ACCE·GYRO 0.5초, PRES 2초, GNSS 3초입니다. 이 값은 실험 설정입니다. 학습·검증에서 결정하고 시험 전 고정합니다. `load_signals(path, max_age_s={"GNSS": 1.0})`처럼 채널별로 지정할 수 있습니다. 원래 품질 플래그가 필요한 실험은 `recorder.recording.iter_inputs(path)`를 사용합니다.

모델과 예측을 고정한 후 별도 채점 과정에서만 다음 코드를 사용합니다.

```python
from recorder.bridge import load_points
from recorder.recording import reference_only

marks = load_points(path)  # [(측정 시작 후 초, 정수 지점 번호), ...]
modes = reference_only(path)["modes"]  # [(시각 ns, 휴대 방식, 이동 상태), ...]
```

- 종류는 waypoint, entrance, gate, connector_entry, landing, platform, turn입니다. 휴대 방식은 hand, pocket, other이며 이동 상태는 walk, run, still, stairs, escalator, elevator, other입니다.
- 별도 관리하는 역·지도 버전별 기준점 표의 열은 `point_id,x_m,z_m,floor`입니다. 지점 번호로 위치와 층을 연결하고, 위치 단위는 해당 지도와 같은 미터 좌표계로 맞춥니다. 반복 방문 순서를 유지합니다. GPS나 모델의 예측 좌표로 정답을 만들지 않습니다.
- 알려진 출발점은 평가 분모에서 제외합니다. 나머지 실측 지점마다 **같은 층이며 수평 오차 5m 이내**인지 확인합니다. 이동 중간의 위치를 보간해 정답을 늘리지 않습니다. 수동 입력은 사람의 반응 지연과 키 조작에 따른 센서 변화가 있으므로 지점 통과 시각의 근사값으로 명시합니다.
- 참가자·세션·경로 중복 여부를 비공개 관리표로 확인하고 분리 후 윈도우를 만듭니다. 앱은 참가자 식별 정보를 수집하지 않으므로 익명 세션 ID만으로 같은 사람이 포함됐는지 판단할 수 없습니다. 자세한 기준은 [평가 원칙](../PROTOCOL.md)을 따릅니다.

## 빌드와 테스트

`recorder` 폴더에서 Windows용 JDK 21, Android API 36 빌드 도구와 플랫폼, Python과 NumPy, SciPy를 사용합니다. 자기장 연동 테스트는 이 저장소의 `signal_match`와 `field_turn`을 불러옵니다. 원본 보행 자료는 필요하지 않습니다. 기본 도구 경로는 `%LOCALAPPDATA%\StationGuideBuild`이고 `STATION_ANDROID_TOOLS`로 바꿀 수 있습니다. 하위 경로는 `java/jdk-21*/bin`, `platform/android-36/android.jar`, `tools/android-16`입니다. 빌드 경로는 프로젝트 밖의 동기화되지 않은 로컬 폴더로 지정합니다.

```powershell
python -B -X utf8 build.py
```

이미 만든 APK나 서명키를 열지 않고 합성 기록 회귀 검사만 반복하려면 `python -B -X utf8 build.py --tests-only`를 실행합니다. 이 명령은 JDK와 Python을 사용하고 Android SDK 컴파일 및 서명 단계는 건너뜁니다.

기본 출력은 도구 경로 안의 `recorder-out/Jihagil-Recorder-1.3.0.apk`와 `verify-recorder-1.3.0.txt`입니다. 같은 이름의 출력이 이미 있으면 중단합니다. 다시 빌드할 때는 `--out`으로 프로젝트 밖의 새 출력 폴더를 지정합니다. 서명키나 비밀번호 파일은 공유하지 않습니다.

빌드 중 앱과 같은 Java 기록기에 120초 합성 신호를 넣고 Python에서 결과 ZIP과 모델 입력을 검사합니다. 13,260건의 정상 신호, 시간 역전·중복·범위 오류 11건, GPS 61초 간격, 비어 있는 센서, 휴대 방식 변경, 반복 방문, 라벨 변조 시 모델 입력 불변, 불완전한 파일 거절, 단위·시간 변환과 지연 상한을 검사합니다. 빌드한 APK는 정렬·서명·권한·패키지·내부 파일 검사를 거칩니다. 어떤 기기에도 자동 설치하지 않습니다.

회전벡터를 켠 합성 세션은 GPS 꺼짐, 값 3개와 5개를 주는 기기, 중복 시각, 잘못된 벡터, 3초 공백, 지연 경계 500·501ms를 검사합니다. 별도 세션으로 센서 없음·수신 대기·등록 실패 상태에서도 다른 신호가 유지되는지 확인합니다. 파일 누락, 알 수 없는 파일 추가, 스키마와 내용의 불일치는 검사에서 거부합니다.

[자기장 회귀 검사](tests/check_magnetic.py)는 자기장 단독과 회전벡터 동시 선택, 이전 버전, 센서 미탑재·수신 대기·등록 실패, 500·501ms 지연, 잘못된 값·시각·메타데이터, 라벨 격리와 실제 특징 추출기 연계를 확인합니다. 중력이 +z 방향인 합성 측정에서 자기장 (12, −16, 15)µT를 입력하면 전체 25µT, 수직 15µT, 수평 20µT가 되어야 합니다.

실제 기기에서는 권한 거절, GPS 수신 전후, 회전벡터·자기장의 축과 수신 주기, 주머니 잠금과 음량 키, 전경 이탈, 저장 취소·재시도, 재실행 후 저장본 유지까지 별도로 확인합니다. 다음 측정에서 자기장이 다시 꺼졌는지도 확인합니다. 위 합성 시험은 이 기기 동작과 지하 위치 정확도를 검증하지 않습니다.
