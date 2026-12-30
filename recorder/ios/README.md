# 지하길 · iPhone 보행 기록

한 대의 iPhone으로 보행 중의 위치 신호와 관성 센서, 카메라 기반 상대 이동을 함께 기록하는 연구용 앱이다. 사용자 화면은 **데이터 모으기**와 **데이터 모으기 종료** 두 버튼만 제공한다. 사진, 동영상, 음성, 카메라 특징점, 주변 공간 지도는 파일에 쓰지 않는다. 별도의 네트워크 업로드나 분석 SDK가 없다. 좌표와 이동 경로 자체가 민감한 정보이므로 공개 저장소에 올리지 않는다.

## 사용 방법

1. iOS 16 이상에서 [ARKit 세계 추적](https://developer.apple.com/documentation/arkit/arworldtrackingconfiguration)과 가속도계·자이로를 지원하는 실제 iPhone으로 실행한다. **데이터 모으기**를 눌러 카메라와 동작 접근을 허용한다. 위치는 선택 사항이며 거절하면 위치 파일에 열 이름만 남는다.
2. 휴대폰을 세로로 들고 후면 카메라가 주변을 향하게 한다. **경로 추적 중**이 보일 때 시작한다. 카메라가 가려지거나 조도가 부족하면 **경로 추적 대기**와 원인이 보인다. 주머니에서 카메라가 가려진 구간은 별도 위치 정답을 얻을 수 없다. 다른 센서는 계속 기록한다.
3. **데이터 모으기 종료**를 누르면 파일 앱에서 **나의 iPhone → 지하길 → 일시와 임의 번호로 이루어진 폴더**를 확인할 수 있다. 폴더 전체를 선택해 압축하거나 그대로 PC로 복사한다. 역과 기준점 이름, 층, 건물별 분할은 PC에서 붙인다. 앱 제거 전 필요한 폴더를 안전한 곳으로 옮긴다.
4. 다른 앱으로 전환하거나 카메라 세션이 중단되면 현재 측정을 종료한다. 재개 시 새 측정을 시작해야 한다. 이전 경로와 새 경로의 원점은 다르다. 화면 잠금 방지는 측정 중에만 켠다.

## 데이터와 검사

[저장기](App/WalkLog.swift)와 [센서 처리](App/Recorder.swift)는 한 개의 메인 큐에서 호출된다. 생성 직후와 이후 약 1초마다 현재까지 들어온 행을 기록하고 메타데이터를 교체한다. 강제 종료 시 마지막 저장 이후의 표본이 유실될 수 있다. 저장 공간이 부족하거나 기록 중 파일을 이동하면 불완전한 세션이 생길 수 있다. 자동 백업 제외 속성을 세션 디렉터리에 설정한다.

| 파일 | 내용 |
|---|---|
| session.json | jihagil.walk.v2, ios, 세션 ID, 길이(ns), 종료 상태. 시뮬레이터는 synthetic=true |
| imu.csv | acc, gyro, mag, baro. 기압은 x만 있고 y와 z는 공란 |
| location.csv | corelocation, 위경도, 수평 정확도(m) |
| pose.csv | tracking일 때만 카메라 위치(m)와 카메라에서 세계로 보내는 회전 쿼터니언 x·y·z·w. paused, stopped에서는 좌표 공란과 사유 |

- **complete**는 수동 종료 시 가속도계와 자이로, 유효한 추적 위치가 최소 한 번씩 들어왔다는 뜻이다. 장시간 연속 추적이나 측량 정확도를 보증하지 않는다. **interrupted**는 기록 중이거나 전경 이탈이나 카메라 중단이 발생한 세션이다. **error**는 필수 신호 부재 또는 센서·저장 오류를 나타낸다. 저장 자체가 실패하면 이전 체크포인트의 interrupted가 남을 수 있다.
- [Core Motion 시각](https://developer.apple.com/documentation/coremotion/cmlogitem/timestamp)은 시작 시의 systemUptime을 빼 ns로 기록한다. ARFrame의 촬영 시각과 동일한 시간축을 사용한다고 가정하며 오프셋을 임의로 끼워 맞추지 않는다. 원점 이전이거나 미래인 센서값과 채널 내부에서 시각이 중복되거나 역전된 값은 버린다. AR 시각 불일치 또는 400ms 초과 지연은 현재 시각의 paused로 처리한다. 1.5초 넘게 프레임이 오지 않으면 대기로 표시한다. 안드로이드 기기나 다른 iPhone과 원점이 공유되지 않는다.
- [Core Location 측정 시각](https://developer.apple.com/documentation/corelocation/cllocation/timestamp)은 매 수신 시점에 현재 날짜와의 차를 uptime에서 빼서 변환한다. 측정과 수신 사이에 사용자 또는 시스템이 시계를 바꾸면 시차가 생길 수 있다. 중복 날짜와 음수 [수평 정확도](https://developer.apple.com/documentation/corelocation/cllocation/horizontalaccuracy)를 거른다. corelocation은 OS가 제공한 위치이며 위성 단독 수신 여부는 알 수 없다. 수신 시각 recv_ns는 앱 콜백에서 기록하므로 큐 대기 시간도 포함한다. 위치는 10초, 움직임은 1초, 기압은 5초를 넘겨 수신이 없으면 UI가 대기로 바뀐다.
- [가속도](https://developer.apple.com/documentation/coremotion/getting-raw-accelerometer-events)는 중력을 포함한 원시 세 축에 −9.80665를 곱해 Android의 부호와 단위에 맞춘다. [플랫폼의 부호 차이](https://github.com/tszheichoi/awesome-sensor-logger/blob/main/COORDINATES.md)와 [Android 가속도 정의](https://developer.android.com/reference/android/hardware/SensorEvent)를 따랐다. 화면이 위로 향한 채 정지하면 z가 약 +9.81m/s²여야 한다. 자이로는 rad/s, 자기장은 µT, [기압](https://developer.apple.com/documentation/coremotion/cmaltitudedata/pressure)은 kPa에 10을 곱한 hPa다. 가속도계와 자이로는 100Hz, 자기장은 25Hz로 요청하며 실제 주기는 기기가 정한다. 지원하지 않거나 권한이 없는 센서의 값을 대신 만들지 않는다.
- [중력 정렬](https://developer.apple.com/documentation/arkit/arconfiguration/worldalignment-swift.enum/gravity)에서 +Y는 위이고 최초 카메라의 수평 전방은 −Z다. 실제 북쪽이나 역 지도 축과 바로 일치하지 않는다. 카메라 자세는 [ARCamera.transform](https://developer.apple.com/documentation/arkit/arcamera/transform)을 사용하므로 세로 화면으로 회전시킨 관성 축과 혼동하지 않는다. ARKit도 휴대폰 센서를 함께 이용한다. 이것은 독립 측량 정답과 구별하여 약한 학습 기준으로만 사용한다. 꺾임, 계단, 재추적 등의 구간은 [PC 정렬 도구](../trajectory/align.py)에서 점검한다.

## 빌드와 실행

Mac에서 Xcode와 [XcodeGen](https://github.com/yonaskolb/XcodeGen)이 필요하다. 디렉터리는 recorder/ios다. 빌드 중 Swift 스크립트가 로컬에서 불투명 앱 아이콘을 생성한다. 생성 프로젝트와 아이콘 카탈로그는 버전 관리에서 제외한다.

```bash
brew install xcodegen
bash prepare.sh
open Jihagil.xcodeproj
```

직접 기기에 설치할 때는 Xcode의 Signing & Capabilities에서 팀과 등록 가능한 고유 앱 ID를 선택한다. TestFlight 배포 없이 개발 서명으로도 연결된 iPhone에서 기기 검사를 할 수 있다. 기본 번들 ID는 kr.jihagil.recorder다.

[GitHub Actions](../../.github/workflows/recorder-ios.yml)는 recorder-ios-* 브랜치에 푸시하거나 수동으로 실행할 때 시뮬레이터용 앱을 빌드한다. macos-15에 설치된 안정 Xcode 26 계열을 사용한다. 인증서 없이 컴파일한 다음 시뮬레이터에서만 임시 로컬 서명을 사용한다. 시뮬레이터 빌드를 iPhone에 설치할 수는 없다. CI에서 쓰는 [합성 시험](check-smoke.py)은 Debug 시뮬레이터에서만 -RecorderSmoke 인수로 작동한다. 세션을 하나 쓰고 파일 폭, 센서명, 시각 순서, 가림 상태와 정상 자세, 종료 상태를 확인한다. 실제 카메라나 센서를 시험하지 않는다.

실기기 확인 시에는 먼저 한 자리에서 화면을 위로 두고 가속도 부호와 기압 단위를 확인한다. 이후 세로로 들고 주변이 보이는 곳에서 짧게 걸어 시작점으로 돌아온다. 가린 구간이 paused로 분리되는지, 위치 권한을 거절했을 때도 나머지 센서가 기록되는지, 전경 이탈 후 중단으로 남는지, PC가 읽는지 확인한다. 기준 위치가 있는 구간에서만 드리프트와 시각 오차를 검증한다.

## 선택적 TestFlight

[Apple의 업로드 요구 사항](https://developer.apple.com/help/app-store-connect/manage-builds/upload-builds/)에 맞는 Apple Developer 팀과 App Store Connect의 앱 레코드, App Store 배포용 프로비저닝 프로파일과 인증서가 필요하다. GitHub의 testflight 환경에 기본 브랜치만 허용하고 환경 Secrets에 아래 이름을 등록한다. 비밀값 자체는 저장소, 대화, 문서, 빌드 로그에 쓰지 않는다.

| 키 | 값 |
|---|---|
| IOS_TEAM_ID | Apple 개발자 팀 ID |
| IOS_BUNDLE_ID | 해당 앱과 프로비저닝 프로파일에 맞는 번들 ID |
| IOS_CERTIFICATE_BASE64 | 개인키를 포함한 Apple Distribution .p12 파일의 Base64 |
| IOS_CERTIFICATE_PASSWORD | 위 .p12를 내보낼 때 사용한 비밀번호 |
| IOS_PROFILE_BASE64 | 같은 앱의 App Store .mobileprovision 파일의 Base64 |
| ASC_KEY_ID | App Store Connect 팀 API 키 ID |
| ASC_ISSUER_ID | 해당 발급자 ID |
| ASC_PRIVATE_KEY_BASE64 | 업로드 권한을 가진 위 키의 .p8 파일의 Base64 |

저장소 소유자가 Actions → Jihagil iPhone recorder → Run workflow에서 기본 브랜치를 선택하고 내부 테스트 업로드를 켜야 한다. 시뮬레이터 검사가 성공하면 [서명 스크립트](sign.sh)가 팀, 앱 ID, 만료일, 배포 유형과 인증서 일치를 확인한다. 이전에 올린 빌드보다 번호가 높아야 한다. 프로파일과 임시 키체인은 작업 후 정리한다. 내부 테스트 전용으로 내보낸 단일 IPA를 검증하고 업로드한다. Apple의 처리가 끝나면 TestFlight의 내부 그룹에 빌드와 본인 계정을 추가하고 기기에서 초대를 수락한다. 저장소의 시험 기록은 업로드하지 않는다.
