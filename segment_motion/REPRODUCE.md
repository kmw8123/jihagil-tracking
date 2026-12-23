# 지하길 수평 오차 신경망의 재현과 이식

## 자료를 받기 전에 실행할 수 있는 검사

저장소 루트에서 수행한다. 첫 명령은 표준 라이브러리만 사용해 원본 코드와 결과의 SHA-256, 학습 분할·가중치 모양·측정 분모·예측별 합계와 재생 일치를 확인한다. 뒤의 검사에는 Python 연구 환경 또는 Node.js가 필요하다. 이 단계에서는 훈련하거나 원시 센서 자료를 재생하지 않는다.

```powershell
python -B -S -m segment_motion.verify
python -B -m unittest tests.test_segment_motion tests.test_carry_chord
node --test segment_motion/network.test.mjs segment_motion/stream.test.mjs
```

## 실측 재생에 필요한 자료

[프로젝트 준비](../REPRODUCE.md), [후보 조합과 훈련 경로 분리](../history_rank/METHOD.md), [휴대폰의 기압 유무 실험](../pressure_pair/REPRODUCE.md)을 먼저 재현한 환경을 사용했다. IPIN 다섯 건물 훈련 311건의 교차 예측과 개발 63건, 보조 비교용 2017년 3개 건물 개발 9건의 이전 예측이 있어야 한다. 기존 실험에 사용한 기압·무선 자료와 위치 모델의 출처 및 이용 조건은 해당 지침을 따른다. 원시 기록과 참가자 및 송신기 정보는 저장소에 포함하지 않는다.

새로 계산할 때는 별도의 실험 사본에서 시작한다. 이 폴더의 생성 JSON 및 로컬 Jihagil/segment-motion-01은 새 실행용 빈 경로로 준비한다. 기존 실행 결과와 로컬의 선행 실험은 보존한다. 재학습에는 NumPy, SciPy, scikit-learn, threadpoolctl과 로컬의 신뢰할 수 있는 선행 학습 파일이 필요하다. 계산 순서에 따른 오차를 줄이기 위해 각 수치 라이브러리는 단일 스레드로 제한했다.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
$env:NUMEXPR_NUM_THREADS='1'
python -B -m segment_motion.prepare
python -B -m segment_motion.compare
python -B -m segment_motion.fit
foreach ($mode in 'phone','external','policy') {
    python -B -m segment_motion.cache $mode
}
foreach ($mode in 'research','phone','external','policy') {
    python -B -m segment_motion.evaluation $mode
    python -B -m segment_motion.portable $mode
}
python -B -m segment_motion.guard
python -B -m segment_motion.crossover
python -B -S -m segment_motion.verify
```

- [정렬](prepare.py)은 알려진 첫 위치와 층으로 시작한 두 기존 시스템의 예측을 로컬에 저장한다. [진단](compare.py)은 이미 계산된 결과만 채점한다. 각 표식에서 직전 반초 관측을 사용하고, 개발 표식 중간을 보간해 채점하지 않는다.
- [학습](fit.py)은 훈련 자료만 사용한다. [신경망](network.py)은 은닉층 40개, 20개의 tanh와 선형 2출력으로 구성했다. 82개 특징에 평균을 빼고 표준편차로 나눈 뒤 ±6으로 제한한다. 가중치 초기화 시드 71457, 섞기 시드 71458, Adam 방식 갱신, 배치 192, 32회 학습이다. 손실은 2차원 오차에 대한 완만한 절댓값 함수와 3m·5m 바깥에서 증가하는 시그모이드 함수의 합이다. [숫자 파일](model.json)을 다시 읽었을 때 추론 결과가 동일해야 한다.
- [보조 입력](cache.py)에는 관성 변위와 후보・이전 추정치만 저장한다. [개발 채점](evaluation.py)의 previous는 직전 최종 화면, base는 신경망에 준 화면, selected는 훈련 내부에서 정한 강도, full은 강도 1이다. policy의 previous와 base는 같다. 세 건물에서 위치가 없는 13개 반초에는 관측을 건너뛰지 않는다. 실제 표식 2회가 미확정으로 실패에 포함된다.
- [보정 안정화](guard.py)와 [마지막 위치 보정기 대조](crossover.py)는 추가 분석이다. 앞선 개발 결과를 검토한 뒤 별도 조건을 정했다. 휴대용 모듈의 검증 범위는 첫 보정 신경망과 해당 화면이다.

## JavaScript에서 한 번에 0.5초씩 실행하기

연구용 모듈은 [수치 계산기](network.mjs)와 [이력 관리](stream.mjs)로 나뉜다. 한 보행마다 Tracker를 새로 만든다. 아래 예에서 data는 저장소와 대조한 모델 JSON을 파싱한 결과다.

```js
import { Tracker } from './segment_motion/stream.mjs'
const mode = 'research'
const tracker = new Tracker(data, mode, data.strength[mode])
const position = tracker.update(raw, view, displacement, proposals, scores)
```

- raw와 view는 각각 앞단 위치와 보정된 위치를 담은 [동쪽 m, 북쪽 m, 층]이다. 위치가 없으면 둘 다 null이다. displacement는 마지막 반초의 [동쪽 m, 북쪽 m] 이동량이고 빠졌으면 null이다. 입력을 건너뛰면 시각이 어긋난다.
- 0부터 시작하는 짝수 틱에는 [동쪽 m, 북쪽 m] 후보 여덟 개와 점수 여덟 개를 보낸다. 없는 후보는 [0,0]과 점수 0으로 채우고 홀수 틱에는 두 배열 모두 null로 둔다. 모드는 무선 후보 포함 시 research, Wi-Fi·BLE를 제외하면 phone이다.
- 최근 위치는 33개까지 보관한다. 이 모듈만으로 GPS·기압·관성 원본을 위치로 바꾸지는 못한다. 기존 지도와 신호로 계산한 앞단 후보가 필요하다. [비교 도구](portable.py)는 PC에서 Python과 Node.js로 실제 앞단 출력을 재생하고 센서와 정답을 외부로 보내지 않는다. 휴대폰의 속도나 전력은 검증하지 않았다.
