# KKWAK RL Simulator — 복구판

원본 GPU 학습 프로그램을 대신하는 교육용 재구현이다. 기존 136차원 인코딩, 5×5 환경, 보상, 맵 생성 및 NPZ 추론 코드는 `core/led_rl`에서 재사용한다. 기존 가중치는 변경하지 않는다. 원본 학습 결과의 완전한 재현은 목표가 아니다.

## 설치 및 실행 (2_PathPlanner 폴더에서)

```powershell
conda create -n kkwak_rl python=3.11 -y
conda activate kkwak_rl
pip install numpy torch
python ../training/PathPlanner/simulator.py
```

Tkinter는 일반적인 Windows Conda Python에 포함된다. GPU 사용은 CUDA 지원 PyTorch 설치가 별도로 필요하다. CPU만으로도 학습 가능하다.

## 첫 실험: 기존 모델

Random map으로 맵을 만들고 Step으로 한 행동씩 진행한다. Run은 자동 진행, Stop은 정지, Reset은 같은 맵 초기화다. Load NPZ는 모델을 교체한다. Sample actions를 켜면 확률에 따라 행동을 추출하고, 끄면 가장 높은 확률을 선택한다. 화면에는 남은 물자, 누적 보상, 행동 확률, 로그에는 실제 logit과 보상이 표시된다. Training rules는 물자를 모두 모으기 전 기지 진입을 금지한다. Deployment rules는 조기 기지 진입을 허용하고 실패 이벤트로 표시한다. 모드 변경 후 Reset을 누른다.

## 두 번째 실험: 직접 학습

```powershell
python ../training/PathPlanner/train.py --updates 100 --envs 16 --steps 64 --device cpu --out runs/first
```

GPU 지원 PyTorch가 있다면 `--device cuda`를 사용한다. 환경 시뮬레이션은 CPU에서 실행되며 신경망 계산만 GPU로 이동한다. 동일 출력 폴더를 덮어쓰지 않으므로 재실행 시 다른 이름을 지정한다.

1. Actor(136→256→256→5)와 Critic(136→256→256→1)을 무작위 초기화한다.
2. 16개의 가상 맵에서 현재 상태를 입력하고, 허용된 행동 중 확률적으로 하나를 선택한다.
3. 환경이 위치와 물자 상태를 바꾸고 보상을 반환한다. 물자 +30, 마지막 물자 추가 +50, 기지 +200, 일반 이동 -1 등이며 거리 기반 shaping이 추가된다. 위험 행동은 학습 마스크에서 제외된다.
4. 64번 반복하여 1024개 상태 전이를 수집한다. 정답 경로를 미리 주는 방식이 아니다.
5. Critic의 가치 예측과 실제 보상을 이용하여 GAE advantage를 계산한다. 종료 및 시간 초과는 이 교육용 구현에서 모두 종료로 처리한다.
6. PPO clipped loss(0.15), 가치 손실, 엔트로피 항을 계산하고 PyTorch의 backward/Adam step으로 가중치를 갱신한다. 같은 rollout을 8 epoch 사용한다.
7. 반복하며 metrics.csv에 학습 중 완료된 에피소드의 성공률과 평균 보상 등을 기록한다. 이는 별도 검증 맵 성능이 아니다.

## 결과 파일

- initial.npz: 학습 전 Actor 가중치
- latest.npz: 마지막 업데이트 Actor 가중치 (PathPlanner 호환 배열 형식)
- latest.pt: Actor/Critic 및 optimizer 체크포인트 (현재 재개 CLI 미구현)
- metrics.csv: 학습 기록 (Excel 등에서 update 대비 success_rate, mean_reward 그래프 확인)

GUI의 Load NPZ로 initial.npz와 latest.npz를 각각 불러와 같은 맵에서 비교한다. 모델 교체 시 같은 맵으로 Reset된다. 100 업데이트는 실습용이며 성능 향상을 보장하지 않는다. 필요하면 더 긴 학습을 별도 출력 폴더에서 실행한다.

## PathPlanner 적용

기존 모델을 덮어쓰지 말고 latest.npz를 models/ 아래 다른 이름으로 복사한 후 config/planner.json의 model 값을 변경한다. 실제 배포 전 여러 맵에서 임무 완료 및 안전성을 비교해야 한다. 원본 전문가 미세조정, GPU 벡터 환경, 학습 재개 및 기존 GUI는 복구하지 않았다.

## 검증 범위

CPU 2 업데이트 smoke test 및 생성 NPZ 로딩, 기존 PathPlanner 단위 테스트 3개 통과. GUI 실제 화면, CUDA, 장시간 학습 수렴은 미검증.
