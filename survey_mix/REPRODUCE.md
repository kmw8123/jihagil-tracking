# 지도 분할 실험 실행 방법

## 표준 라이브러리와 Node.js로 확인

```powershell
python -B -S -m survey_mix.verify
node --test survey_mix/stream.test.mjs
```

첫 명령은 공유한 코드와 결과 사이의 SHA-256, 훈련·개발 분모, 3m·5m와 층 판정의 합, 기존 점수 재현, 트리 구조와 가중치 지문, 스트리밍 대조 집계를 확인한다. 사전 훈련 가중치는 JSON으로 저장하여 임의 코드를 실행하는 객체가 필요 없다. Python 연구 환경에서는 다음 검사도 실행할 수 있다.

```powershell
python -B -m unittest tests.test_survey_mix tests.test_marker_context tests.test_screen_shift
```

## 실측 자료에서 재학습

[공통 실행 환경](../REPRODUCE.md), [훈련과 후보 방식](../history_rank/METHOD.md), [선행 화면 준비](../segment_motion/REPRODUCE.md)를 따른다. 사용자별 원시 보행과 지도, AI Hub 자료와 서울의 지점 모델은 저장소 밖에 둔다. 사용 권한을 받은 원자료가 있어야 앞단을 다시 계산할 수 있다. 훈련용 원시 행과 5개 건물의 지도·후보 예측 캐시, 보행별 단말 수신 기록, 건물별 격자 학습 쌍이 필요하다.

새 작업 사본에서 실행한다. 저장된 보고서를 비교할 수 있게 별도 보관하고 해당 사본의 `survey_mix/`에서만 새 출력 JSON을 작성한다. `survey_mix.LOCAL`은 저장소 밖의 새 실험 폴더여야 한다. 이미 생성한 결과를 덮어쓰지 않는다. 전처리와 이전 실험 캐시는 그대로 유지한다.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -B -m survey_mix.banks
python -B -m survey_mix.survey
python -B -m survey_mix.fit
python -B -m survey_mix.support
python -B -m survey_mix.reach
python -B -m survey_mix.lead
foreach ($mode in @('research','phone','external')) {
  python -B -m survey_mix.evaluate $mode
  python -B -m survey_mix.parity $mode
}
python -B -S -m survey_mix.verify
```

- `banks`는 훈련 기록만 사용해 기존 격자 학습 쌍의 입력, 정답, 가중치를 재생성하고 저장된 배열과 원소별로 대조한다.
- `survey`는 건물별로 보행 기록을 네 묶음으로 나눠 각 분할의 송신기 목록, 관측 분류기, 위치 격자를 다른 세 묶음에서 계산한다. 분류기에는 기존 설정의 ExtraTrees를 쓰고, 격자 후보의 점수에는 해당 건물을 제외한 네 건물의 학습 쌍을 사용한다. 분할별 첫 보행에서 고정된 분류기 확률 이후의 이력 절반을 잘라 재생한다.
- `fit`은 원래의 이득 회귀를 고정한다. 64개 입력, 최대 말단 16개인 회귀 트리 140개, 학습률 0.07, 최소 표본 수 75, L2 계수 4, 난수 714352를 사용한다. 항목별 행과 가중치는 [훈련 코드](fit.py)에 있다. 두 분할을 섞는 경우 각 관측의 기존 가중치를 절반으로 줄인 뒤 전체 평균으로 정규화한다. 두 자료에서 만드는 후보 수는 다를 수 있다. 기존 모델의 모든 분기와 말단 출력을 재현해야 통과한다.
- `evaluate`는 위 세 모델에 동일한 입력 화면을 준다. 각 보행의 중간 지점과 다음 반초에서 잘라 다시 돌려 결과를 대조한다. 개발 대상의 예측이 모두 끝난 다음에 실측 정답을 사용한다. [방문 여부 분류](../route_transfer/coverage.py)는 인접한 표식 두 곳이 훈련 보행에서 정방향 또는 역방향으로 등장했는지 검사한다. 훈련에 같은 두 지점이 각각 나타나도 바로 이웃하지 않았다면 처음 본 조합이다. 실제 통로 전체가 처음이라는 뜻은 아니다.
- `parity`는 시각·출발 원점·이동 정답을 제외한 임시 로컬 예측 파일만 사용한다. 좌표를 담은 중간 파일을 팀 저장소에 올리지 않는다. 조건별 지문을 확인한 뒤 메모리 파이프로 Node.js에 전달해 좌표, 층, 미확정 상태, 보정 횟수를 비교한다. 시간 집계는 PC의 보정 단계 호출만 포함하고 초기 모델 로드와 앞단 센서 처리, 지도 생성 등은 제외한다.
