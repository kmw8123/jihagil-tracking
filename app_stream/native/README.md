# 길안내 앱용 Android 센서 연결 시험

[연결 실험 계획](../PLAN.md) · [수신부](../receiver.mjs) · [Android 인터페이스](MotionBridge.java) · [측정 시계](MotionClock.java)

기존 0.8.1 길안내 앱에서 동의를 받은 보행에 한해 별도 센서 흐름을 여는 테스트 코드다. 이 폴더는 APK를 만들거나 서명하지 않는다. 기존 앱의 GPS 경로와 위치 표시를 유지한다. 측정값·기기 식별자·위치 파일을 저장하거나 서버로 전송하지 않는다.

## 컴파일과 검사

기존 로컬 SDK의 Android API 36과 JDK 21을 사용한다. 기본 도구 경로는 Windows의 `%LOCALAPPDATA%/StationGuideBuild`이며 다른 위치는 `STATION_ANDROID_TOOLS`로 지정한다. 연구 저장소와 같은 상위 폴더에 기존 `station-guide`가 있어야 한다.

```powershell
python -B app_stream/native/android_check.py
```

- [적용 도구](android_check.py)는 기존 StationActivity.java의 지문과 매니페스트를 검사하고 새 임시 폴더에 변경한 소스와 브리지 두 파일만 쓴다. `javac --release 8`과 SDK의 android.jar로 컴파일하고 기존 원본 지문을 다시 대조한다. 직접 생성한 임시 트리는 검사 후 정리한다.
- [시계 검사](MotionClockTest.java)는 기압 단위, 회전벡터, 중복·역순·지연·종료·비어 있는 묶음, GPS 상대 시각을 검증한다. [수명주기 검사](MotionBridgeTest.java)는 같은 브리지 클래스 파일에 [JVM 모의 객체](host_test.py)를 붙인다. 권한·동의 거절, 센서 등록 중 실패, 이전 세션의 콜백, 수신 경계, GPS 시계, 권한 해제와 화면 처리 지연을 시험한다.
- 실기기 권한창, 운영체제의 실제 호출 시각, WebView의 렌더링, 자바스크립트의 JSON 해석, 보행 정확도는 이 검사로 확인되지 않는다. Android 앱과 WebView에서 동작을 확인할 때는 웹 쪽의 별도 실험용 수신부도 함께 있어야 한다.

복사한 Java 원본이 필요한 경우 새 이름으로 `python -B app_stream/native/android_check.py --stage demo`를 실행한다. `stage-demo/src/kr/stationguide/walk/`에만 세 파일을 만든다. 기존 폴더를 덮어쓰지 않는다. 생성된 소스, 컴파일 산출물, 원본 앱 전체는 연구 저장소에 추가하지 않는다.

## 보행 한 번의 흐름

1. 기존 GPS가 시작된 후 웹에서 `window.StationMotion.start(token)`을 한 번 호출한다. 키는 현재 GPS의 양수 토큰이다. 기존 로컬 HOME, 활성 토큰, 전경, 정확한 위치 권한과 현재 위치 구독을 확인한다. 연구용 동의창에서 이번 보행만 허용한다. 이전 토큰과 같은 요청은 무시한다. 동의 전에는 센서 리스너를 열지 않는다.
2. 가속도계·자이로·회전벡터는 각 25ms, 기압은 100ms 간격으로 요청한다. Android가 실제로 전달하는 주기는 다를 수 있다. 기압은 선택 입력이다. 준비가 되면 `station-motion` 이벤트의 `detail`에 `{token,kind:'start',baro:boolean}`을 보낸다.
3. 메인 루퍼에서 약 100ms마다 `{token,kind:'batch',untilNs,rows}`를 보낸다. 행 형식은 `[t_ns, recv_ns, channel, values]`이다. 비어 있어도 시계를 전달한다. 채널은 중력 포함 `acc`(m/s²), `gyro`(rad/s), `rotation`(x,y,z,w), `baro`(Pa)다. 기압 hPa에 100을 한 번 곱한다. 측정 시각이 지난 묶음 안에 있어도 늦게 들어오면 원래 시각을 유지한다. 다음 묶음의 수신 시각은 이전 `untilNs`보다 커야 한다. 측정 시각은 수신 시각까지, 수신 시각은 이번 `untilNs`까지 허용한다.
4. GPS의 원래 `station-location`과 Unix ms는 유지한다. 활성 보행이 시작된 뒤 측정해 수신한 위치만 `detail.motionNs`와 `detail.receivedNs`를 붙인다. 이 값과 센서 시각은 같은 보행의 단조 시계 원점 기준 나노초다. GPS 관측을 정답으로 사용하지 않는다.
5. 시작 전 거절이나 필수 센서 부재에는 `unavailable`, 시작 후 중단에는 `stop`을 보낸다. `window.StationMotion.stop(token)`, GPS 교체·해제, 일시중지나 액티비티 종료에서 리스너와 예약 작업을 해제한다. 화면 응답이 4회 이상 밀리거나 보관 중인 센서 행이 256개를 초과하면 중단한다. 화면이 사라져 마지막 이벤트를 받지 못하더라도 웹에서도 구독을 닫아야 한다. 자동 재개하지 않으며 다시 측정하려면 새 GPS 토큰과 새 동의가 필요하다.

Android 공식 문서에서 [센서 측정값·시각과 기압 단위](https://developer.android.com/reference/android/hardware/SensorEvent), [위치 측정 시각](https://developer.android.com/reference/android/location/Location#getElapsedRealtimeNanos()), [단조 시계](https://developer.android.com/reference/android/os/SystemClock#elapsedRealtimeNanos()), [센서 리스너 등록과 해제](https://developer.android.com/reference/android/hardware/SensorManager), [WebView 인터페이스의 호출 스레드](https://developer.android.com/reference/android/webkit/WebView#addJavascriptInterface(java.lang.Object,%20java.lang.String))를 확인했다.
