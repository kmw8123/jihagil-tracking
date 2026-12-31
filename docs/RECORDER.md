# 팀용 보행 수집기 만들기

[Android](../recorder/walk)와 [iOS](../recorder/ios)의 소스는 한 번의 보행을 `jihagil.walk.v2` 형식으로 저장한다. 팀원 실험용 앱은 원래 설치된 앱과 구분하기 위해 별도 앱 식별자와 이름을 사용한다. 배포용 서명, 계정 정보, 현장 기록은 포함하지 않는다.

## 무엇을 수집하는가

1. **데이터 모으기**를 누르고 센서 권한과 위치 제공 여부를 확인한다. 상대 궤적을 얻으려면 주변의 고정된 구조물이 카메라에 보여야 한다. 기록이 시작된 뒤 화면을 유지한다.
2. **데이터 모으기 종료**를 누른 뒤 저장 완료 메시지를 확인한다. 앱이 중간에 멈췄거나 다른 화면으로 전환됐다면 PC에서 세션 상태도 확인한다.
3. Android는 다운로드 아래 `Jihagil/Jihagil-*.zip`을 복사한다. iPhone은 파일 앱에서 나의 iPhone 아래 수집기 앱의 세션 폴더를 복사하거나 압축한다. 각 폴더의 `session.json`과 CSV를 함께 유지한다.

휴대폰 위치와 기기 움직임만으로 추정하는 본 모델과 달리, 이 수집기는 학습용 비교 궤적을 얻기 위해 ARCore 또는 ARKit이 카메라를 사용한다. 사진·영상·음성을 기록 파일에 넣지 않는다. 기기 주머니 수납이나 화면 가림으로 카메라 추적이 끊긴 시간은 연속 위치 정답으로 쓰지 않는다. AR의 로컬 좌표에도 오차가 쌓이므로 실제 역 좌표와 층을 확인하려면 기준점과 별도 검증점이 필요하다.

| 파일 | 내용 |
| --- | --- |
| `session.json` | 플랫폼, 기록 ID, 기간, 완료·중단·오류 상태 |
| `imu.csv` | 가속도(m/s²), 각속도(rad/s), 지원 기기의 자기장(µT)과 기압(hPa) |
| `location.csv` | 허용한 위치 제공자의 위경도와 수평 정확도(m) |
| `pose.csv` | 카메라 추적 상태, 로컬 3차원 위치(m), 회전 쿼터니언, 중단 사유 |
| Android의 `wifi_summary.csv`, `events.csv` | 시스템에서 조회 가능한 대역별 AP 수와 최대 신호 세기, 기록 도중 음량 낮춤 버튼을 누른 시점. 무선 식별자는 수집하지 않는다 |

`t_ns`와 `recv_ns`는 세션 시작부터 측정·수신까지의 나노초다. 실시간 재생에서는 수신 시각 이전에 샘플을 사용하지 않는다. 위치·세션 명칭이 포함된 원본과 변환 출력은 저장소 밖에 둔다.

## Android 테스트 APK

검증 환경은 Windows x64, Python 3.12, JDK 21, Android SDK Platform 36과 Build Tools 36.0.0이다. SDK Manager에서 두 SDK 항목을 설치하고 `JAVA_HOME`, `ANDROID_SDK_ROOT`를 설치 위치로 설정한다. PATH에 추가된 `javac`와 `ANDROID_HOME`도 인식한다. 기존 연구 도구 경로가 있는 PC에서는 `STATION_ANDROID_TOOLS` 아래의 JDK·SDK·AAR만 재사용할 수 있다.

[빌드 스크립트](../recorder/walk/build_walk.py)는 ARCore 1.58.0 AAR을 로컬에서 찾고, 없으면 Google Maven에서 임시 폴더에 받아 고정된 SHA-256과 대조한다. 오프라인에서는 같은 버전 파일을 `ARCORE_AAR` 환경 변수에 지정한다. 아래 명령은 저장소 최상위에서 실행한다.

~~~powershell
$out = Join-Path $env:TEMP ("jihagil-local-" + [guid]::NewGuid())
python -B -X utf8 recorder/walk/build_walk.py --out "$out"
python -B -X utf8 -m recorder.trajectory "$out/android-synthetic.zip" --out "$out/check" --station-id sandbox --split unassigned
~~~

출력 폴더는 새 경로여야 한다. Java 시험 두 개를 실행한 뒤 APK의 서명·정렬·포함 파일을 검사한다. 결과물은 `Jihagil-Recorder-sandbox.apk`, `verify-android.txt`, Java 시험에서 생성한 `android-synthetic.zip`이다. 검증한 합성 기록은 16초에서 유효 창 14개가 만들어졌고 `synthetic=true`, `training_eligible=false`였다. 이 자료로 현장 성능을 산출하지 않는다.

- Android 8.0 이상을 대상으로 한다. APK를 기기로 복사해 설치하거나 USB 디버깅을 허용한 테스트 기기에 `adb install "$out/Jihagil-Recorder-sandbox.apk"`로 설치한다.
- 앱 ID는 `kr.jihagil.recorder.walk.sandbox`다. 서명 키는 빌드마다 임시로 만들고 빌드 후 폐기한다. 이전 테스트 앱 위에 다른 빌드를 덮어쓸 수 없다. 재설치 전 기존 기록과 미저장 세션을 먼저 확인한다.
- ARCore가 동작하지 않아도 일부 기기에서는 센서만 저장할 수 있다. 이때 `pose.csv`의 실제 추적 구간부터 확인한다. 기기와 권한에 따라 자력계·기압계·위치·Wi-Fi 요약도 누락될 수 있다.

## iPhone 시뮬레이터

macOS에 Xcode, iPhone 시뮬레이터 런타임, XcodeGen과 Python 3를 준비한다. 최소 iOS는 16이다. 아래 명령은 로컬 Debug 빌드에서 실제 센서 대신 고정된 시험 신호로 앱 실행·저장·세 파일 형식을 확인한다.

~~~bash
cd recorder/ios
export RUNNER_TEMP="$(mktemp -d)"
bash prepare.sh
xcodebuild -project Jihagil.xcodeproj -scheme Jihagil -configuration Debug \
  -destination 'generic/platform=iOS Simulator' -derivedDataPath "$RUNNER_TEMP/sim-build" \
  CODE_SIGNING_ALLOWED=NO build
bash smoke.sh
cd ../..
python3 -B -m recorder.trajectory "$RUNNER_TEMP/ios-synthetic.zip" \
  --out "$RUNNER_TEMP/check" --station-id sandbox --split unassigned
~~~

[prepare.sh](../recorder/ios/prepare.sh)는 아이콘과 Xcode 프로젝트를 만든다. [smoke.sh](../recorder/ios/smoke.sh)는 `kr.jihagil.recorder.sandbox`의 시뮬레이터 앱을 실행해 이번 실행이 만든 기록만 검사한다. 결과 ZIP과 실행 화면은 `RUNNER_TEMP` 아래에 생긴다. 테스트 전용 실행 인자는 Debug 시뮬레이터에서만 활성화된다.

실기기는 Xcode에서 생성한 프로젝트를 열고 팀과 고유한 번들 ID를 선택해 설치한다. ARKit의 월드 트래킹, 가속도계, 자이로와 카메라 권한이 필요하다. 시뮬레이터 시험에는 위 기본 번들 ID를 사용한다. 시뮬레이터 실행이나 실기기 권한 동작은 이번 Windows 검증 범위에 포함되지 않았다. Windows에서는 두 plist와 합성 CSV를 이용한 검사기·PC 변환만 확인했다.

## PC 데이터셋 변환

실제 기록은 합성 시험과 분리한다. 파일 하나를 검사할 때는 아래처럼 경로와 역 이름을 지정한다. 여러 역·기록을 사용할 때는 [데이터 실습](DATA.md)의 manifest와 기준점 절차를 따른다.

~~~powershell
python -B -X utf8 -m recorder.trajectory "$HOME/jihagil-private/raw" --out "$HOME/jihagil-private/review" --station-id gangnam --split unassigned
~~~

먼저 `status`, `pose_time_coverage`, `warnings`, `reference_type`, `training_eligible`을 살핀다. 같은 건물의 기록이 학습·검증·시험에 섞이지 않도록 분리한다. 상대 궤적만 있는 기록의 이동거리 오차와 지도에 맞춰 검증한 실제 위치 오차는 따로 평가한다.
