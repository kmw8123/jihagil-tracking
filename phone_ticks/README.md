# 안드로이드 기록기에서 보행 모델로 센서값 전달하기

[PhoneTicks](live.mjs)는 Android 센서 콜백을 물리 시각 기준 250ms 단위로 묶는다. [InputStream](../imu_bridge/input.mjs)은 이 묶음으로 24개 특징과 방향을 계산한다. [Displacement](../imu_bridge/live.mjs)는 두 묶음 모두 유효할 때 500ms 변위를 만든다. 이 모듈은 PC에서 실행을 검증했다. 기존 APK에는 설치하지 않았다.

## 센서와 단위

현행 [Capture](../recorder/src/kr/jihagil/recorder/Capture.java)의 구독 항목과 [SessionLog](../recorder/src/kr/jihagil/recorder/SessionLog.java)의 저장값을 [Android 센서 규격](https://developer.android.com/reference/android/hardware/SensorEvent#values)과 대조했다.

| 채널 | 기록 형식 또는 네이티브 입력 | 250ms 출력 |
| --- | --- | --- |
| acc | acc.csv의 기기 축 원가속도, 중력 포함 m/s² | accel에 그대로 전달 |
| gyro | gyro.csv의 기기 축 회전 속도 rad/s | gyro에 그대로 전달 |
| rotation | 선택한 rotation.csv의 x, y, z 또는 네이티브 x, y, z, w | 기기 축의 중력 벡터 m/s² |
| baro | baro.csv의 기압 Pa | pressure에 측정 경과 초와 hPa, pressureHpa에 이번 구간의 최신값 또는 null |
| gravity | 네이티브 확장, 중력 벡터 m/s² | gravity에 그대로 전달 |
| linear | 네이티브 확장, 중력 제외 m/s² | 같은 시각 또는 앞선 200ms 미만의 중력을 더해 accel로 전달 |

현행 기록기는 linear와 gravity를 저장하지 않는다. acc에 중력을 한 번 더 더하면 안 된다. Android 기압 콜백의 hPa를 직접 넣는다면 입력 전 100을 곱해 기록기와 같은 Pa로 맞춘다. 변위 모듈과 동일하게 25,000~115,000Pa만 받는다. 가속도·자이로·회전은 50Hz, 기압은 10Hz로 요청하지만 실제 측정 시각을 사용한다. accuracy는 센서가 보낸 상태값이며 쿼터니언의 w로 해석하지 않는다.

기록기 v1에는 회전이 없고 v2에는 회전이 있다. v3는 자기장을 기록하며 회전은 별도 선택이다. [기록기 안내](../recorder/README.md)의 ‘휴대폰 방향도 기록하기’를 선택하고 센서가 정상 수신돼야 기존 ZIP으로 방향을 계산할 수 있다. 미수신·권한 문제·장치 부재로 회전벡터와 중력 모두 없으면 해당 틱은 결측이다. 지면이 평평하거나 폰이 정면을 본다고 가정하지 않는다.

### 쿼터니언의 부호와 축

Android 기기 좌표를 세계 좌표로 회전시키는 [회전 행렬](https://android.googlesource.com/platform/frameworks/base/+/master/core/java/android/hardware/SensorManager.java#1684)의 세 번째 행을 쓴다. 정규화한 쿼터니언 순서가 (x, y, z, w)이면 기기에서 보는 상향 벡터는 다음과 같다.

```text
9.81 × [2(xz − yw), 2(yz + xw), 1 − 2(x² + y²)]
```

화면이 위를 볼 때 정지한 가속도와 같은 +z 방향이다. 원시 네이티브 입력은 부호 있는 w를 보존한다. 5번째 방위 정확도는 사용하지 않는다. 세 성분만 있는 기록은 Android의 세 성분 처리와 같이 w를 √max(0, 1 − x² − y² − z²)로 복원한다. 원래 부호 있는 음수 w만 생략된 경우에는 그 부호를 복원할 수 없다. 회전벡터 제곱합이 1.003 이상이면 거부하고 반올림 오차 범위의 벡터는 정규화한다. 이 계산은 자이로의 중력축 투영에 쓰며 사용자의 초기 진행 방향은 별도로 필요하다.

## 실시간 호출

[센서 측정 시각](https://developer.android.com/reference/android/hardware/SensorEvent#timestamp)과 수신 시각은 같은 부팅 시계에서 기록 시작 시각을 뺀 정수 나노초다. t_ns는 물리적 측정 시각이고 recv_ns는 콜백을 받은 시각이다. JS로 넘기기 전에 기준 시각을 빼고, 센서 콜백과 타이머를 같은 순차 큐에서 처리한다.

```js
import {PhoneTicks} from './phone_ticks/live.mjs'
import {Displacement} from './imu_bridge/live.mjs'

function startWalk(model, headingRad, emit) {
  const phone = new PhoneTicks({acceleration:'acc', gravity:'rotation', delayNs:0})
  const displacement = new Displacement(model, headingRad)

  function publish() {
    const packet = displacement.step(phone.step(phone.dueNs))
    if (packet) emit(packet)
  }
  return {
    sensor(event) {
      while (phone.dueNs < event.recv_ns) publish()
      return phone.push(event)
    },
    timer(elapsedNs) {
      while (phone.dueNs <= elapsedNs) publish()
    },
    close() { phone.close() }
  }
}
```

- 이벤트 형식은 `{channel, t_ns, recv_ns, values}`다. values는 축 순서의 배열이고 기압만 원소 한 개다. 기기의 회전벡터를 선택했으면 중력 채널을 동시에 넣지 않는다. 타이머는 센서 무수신 중에도 작동해야 한다. 비어 있는 틱은 명시적으로 처리한다.
- nextNs는 물리 구간의 끝 T, dueNs는 실제 발행 마감 T + delayNs다. 기본 지연은 0이다. 첫 구간은 [0, 250ms], 다음은 직전 끝을 제외하고 이번 끝을 포함한다. 수신 시각이 마감과 같으면 이벤트를 먼저 넣는다. 마감 이후 도착한 과거 측정은 버리며 이미 발행한 추정값은 바꾸지 않는다. T를 넘는 측정값은 다음 구간까지 보류한다.
- 선택 지연은 250ms보다 작아야 한다. 10ms 지연이면 물리 시각 250ms에 대한 추정은 260ms에 이용 가능하다. 실시간 평가에는 발행 지연을 반영해야 한다. 원본 녹화가 끝나면 마지막 완전한 물리 구간까지 발행하고 남은 부분은 partial로 집계한다. 늦은 표본은 late, 가속도에 더할 중력이 없는 linear 표본은 unpaired로 집계한다.
- 재시작 때 이전 콜백과 타이머를 분리하고 이전 인스턴스를 닫는다. 새 시간 원점과 새 PhoneTicks, InputStream, Pace 또는 Displacement 인스턴스를 사용한다. 이전 필터나 회전값을 다음 보행에 이어 쓰지 않는다.
- 지도까지 연결하는 WalkSession에는 `{...batch, station:unit.id}`를 전달한다. 경로, 도착점과 정답 좌표를 넣지 않는다. 기압이 없으면 빈 배열을 전달하며 층은 이 모듈에서 추정하지 않는다.

## 재현과 개인정보

연구 저장소 루트에서 실행한다. 기기 축·시각·재시작은 Node.js, 실제 기록기 형식은 JDK와 Python 표준 라이브러리로 검사한다.

```powershell
node --test phone_ticks/live.test.mjs
python -B -m unittest discover -s tests -p 'test_phone_ticks.py' -v
python -B -m phone_ticks.check_logger --with-model
```

[Java 검증기](check_logger.py)는 기존 [SessionLogTest](../recorder/tests/SessionLogTest.java)를 실제 기록기 클래스와 컴파일하고 일시적인 모의 ZIP 8종을 만든다. 검사 후 자동 제거한다. [저장한 집계](synthetic.json)는 [로컬 모델](../stride_bridge/README.md) 지문을 확인한 뒤 계산했다. 가중치가 없으면 --with-model을 빼고 입력만 검사할 수 있다.

| 모의 입력 | 총 틱 | 사용 가능 / 결측 | 즉시 발행 시 마감 손실 | 10ms 지연 시 마감 손실 |
| --- | ---: | ---: | ---: | ---: |
| v1, 회전 없음, 13,200개 표본 | 480 | 0 / 480 | 717 | 0 |
| v3, 회전 포함, 300개 표본 | 12 | 8 / 4 | 9 | 0 |

v3에서 사용 가능한 8회는 모두 정지로 판정했다. 지연을 적용해도 두 사례의 유효 틱 수는 같았다. 720개 자세에 대해 회전축·부호를 대조했고 결측 후 복구, 측정 순서 오류, 미래 표본 보류, 기압 변환, 정지와 이동, 시작 경계도 확인했다. 위 수치는 모의 입력의 전송 손실과 필터 동작만 나타낸다. 실제 기기 분포나 국내 지하철 위치 정확도는 확인하지 않았다.

동의를 받아 로컬에 보관한 기존 기록을 검사할 때만 다음 명령을 쓴다.

```powershell
python -B -m phone_ticks.replay "$env:RECORDER_ZIP" --rotation --with-model --delay-ms 10
```

[재생기](replay.py)는 메타데이터와 acc·gyro·baro만 열며 --rotation 지정 시에만 회전 파일도 연다. GPS·자기장·Wi-Fi·정답 지점·휴대 방식·이동 종류를 읽지 않는다. 파일을 풀지 않고 입력과 종료 시각만 로컬 파이프로 보낸다. 세션 ID와 경로, 개별 센서값을 출력하지 않는다. ZIP, 좌표, 가중치, 로그를 연구 저장소에 복사하거나 올리지 않는다.
