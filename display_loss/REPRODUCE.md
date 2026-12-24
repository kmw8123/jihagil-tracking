# 연속 보정을 재현하는 방법

## 원본 없이 결과 확인

저장소 루트에서 실행한다. 첫 명령은 표준 라이브러리로 입력·가중치·코드의 지문, 건물별 결과, 선택된 배율, 조건별 기준 위치, 3m·5m 경계를 넘은 지점 수와 층 오판 수를 검증한다. JavaScript 검사는 Node.js, 나머지 검사는 프로젝트의 연구 환경을 사용한다.

```powershell
python -B -S -m display_loss.verify
node --test display_loss/stream.test.mjs
python -B -m unittest tests.test_display_loss tests.test_carry_cap tests.test_baseline_shift tests.test_matched_prior
```

## 학습과 검증

[선행 자료](../path_align/REPRODUCE.md)를 준비하고 [실측 자료의 사용 범위](../history_rank/METHOD.md)를 따른다. 훈련과 개발의 같은 실측 보행을 두 모드 또는 여러 수신 조건에서 재사용한다. 각 조건을 새 보행으로 세지 않는다. 로컬 캐시 경로는 [설정](./__init__.py)에서 정한다. 새로 재현할 때는 별도 작업 사본과 비어 있는 캐시 폴더를 사용한다. 이미 저장한 다른 집계는 덮어쓰지 않는다.

```powershell
python -B -m display_loss.prepare train phone
python -B -m display_loss.prepare train research
python -B -m display_loss.fit
foreach ($m in 'research','none','sparse','full') {
    python -B -m display_loss.prepare dev $m
    python -B -m display_loss.evaluate $m
}
python -B -m display_loss.filter_inputs
python -B -m display_loss.evaluate filter
python -B -m display_loss.parity
python -B -S -m display_loss.verify
```

[신경망](network.py)은 시점별 후보의 특징 37개를 은닉층 12개 유닛에 넣고 각 후보에 점수를 준다. 점수의 지수값을 후보 수로 나누고, 원래 위치를 유지하는 고정 가중치 1을 더해 정규화한다. 최대 5m의 상대 변위들을 이 가중치로 평균한다. [표시 단계](screen.py)에서는 직전 시점의 보정량을 이어받고 보정량 변화와 실제 표시 이동을 따로 제한한다. 시간 역순으로 두 제한을 거쳐 손실의 기울기를 전파한다. 추론은 현재까지 받은 정보만 사용한다.

[학습](fit.py)은 난수 시드 714277, 보행 최대 18건씩 묶어 7회 반복한다. 건물·입력 조건별로 층이 일치한 훈련 지점 수의 역수를 가중치로 쓴다. 서로 다른 보행의 보정 이력은 이어지지 않는다. [평가](evaluate.py)는 각 보행의 앞 절반만 재생해 같은 시점의 전체 재생과 대조한다. 모든 화면을 만든 후 정답을 불러와 채점한다. 오차 구간별 이동 내역은 각 결과의 `switches.counts`에 저장한다. 행이 기존 위치, 열이 변경 위치이고 마지막 칸은 층 오판이다.

[표시 모듈과 수치 대조](STREAM.md) · [훈련과 개발 차이](../baseline_shift/) · [선행 위치 대조](../matched_prior/) · [속도 한도 검사](../carry_cap/)
