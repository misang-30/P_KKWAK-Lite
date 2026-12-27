# D_joint 200M 경로선 추종 추가학습 패키지

## 실행
NVIDIA CUDA GPU, Windows 10/11, Python 3.12 (64bit), CUDA 12.8 호환 NVIDIA 드라이버, 설치 시 인터넷 필요. 기존 KKWAK Studio 설치 불필요. ZIP을 새 폴더에 풀고 CMD에서 다음 순서로 실행한다.

```cmd
01_SETUP.bat
02_CHECK.bat
03_SMOKE.bat
04_TRAIN.bat
```

기본 설정: 200M 기존 학습 + 10M 추가 = 210M 총 transitions. 병렬 환경 512, rollout 16, 미니배치 1024, 2 epoch/update, LR 2e-5, 40ms 제어, MuJoCo Warp fused, 원래 Observer 고정, D 표현층+Actor+Critic 공동학습. 스텝은 모든 병렬 환경 합계다. GPU 메모리가 적으면 **첫 본학습 전에** `04_TRAIN.bat --worlds 128` 또는 256. 메모리 큰 GPU는 1024/2048 등으로 조절 가능. 시작 시 OOM이면 원본의 축소 재할당 로직 사용. GPU 실제 적정 world 수는 smoke 및 실행 로그로 판단.

```cmd
04_TRAIN.bat --steps 250000000 --worlds 512
```

위 명령은 총 250M, 즉 기존 200M 대비 50M 추가. 중단은 다른 CMD에서 `STOP.bat`; 같은 학습 설정으로 재실행하면 마지막 저장 지점에서 재개한다. 총 스텝 목표만 늘릴 수 있다. world 수/보상/기타 설정을 변경하려면 별도의 폴더 복사본을 사용하거나 기존 runs/main을 사용하지 않은 백업 이름으로 이동(원본 200M부터 다시 시작). 강제 종료 후 active.lock이 남으면 실제 연구 프로세스가 없는지 확인 후에만 삭제한다. 체크포인트는 매 PPO update 및 종료 시 원자적 저장. 물리/카메라 상태는 재시작 시 초기화되므로 bitwise resume가 아니다.

`04_TRAIN.bat --train-only`는 학습만 수행한다. 학습과 평가를 모두 수행하려면 동일 설정으로 `04_TRAIN.bat` 실행. `05_BASELINE.bat`는 별도 baseline 폴더에서 기존 D 200M을 동일한 평가 시나리오로 검증한다(추가학습 없음). 평가에는 정상 120 + 장애 120 trials, 동일 seed, 기존 평가의 도달 기준을 유지한다. `06_STATUS.bat` 진행도, `07_EXPORT.bat`는 완료/중단 후 저장된 체크포인트를 별도 actor.pt/observer.pt/pair.json으로 변환한다. export는 실제 로봇에 설치하지 않는다. 재실행 시 동일 이름의 export 폴더를 덮어쓰지 않는다.

## 핵심 변경
기존 D_joint 200M의 연구 체크포인트가 포함되어 있으며, 실제 Studio 배포 Actor와 전체 파라미터가 일치함을 CPU에서 검사했다. PPO 옵티마이저는 새 보상에 적응하기 위해 처음 한 번만 초기화하고, 이후 재개 시에는 새 옵티마이저를 복원한다. 기존 D_joint 200M을 고정 anchor로 사용하여 기존 보행 능력을 보존하는 정규화를 적용한다. 구조/입력 110차원/Observer 및 모터 물리 모델은 유지한다. 외부 PID/Pure Pursuit 제어기 없음. 경로 토큰은 원래 관측 인터페이스 그대로 사용. 물리 위치 정답은 보상 및 평가에서만 사용한다.

신규 보상: 현재 순서의 유한 선분 위 진행량 × 경로 근접도, 후진 페널티, 제곱 거리 페널티, 횡방향 진동 페널티, 선 복귀 보상, 회전점 정밀 접근 보너스. 기존 빨간색/조기 초록/낙상 규칙을 유지하고 실패·시간초과 비용을 강화한다. 회전점 보너스는 정확도 개선을 유도할 뿐 정지 명령을 추가하지 않는다. 기존 waypoint 통과 조건은 일단 유지하여 기존 실기체 입력/제어 구조와의 차이를 최소화한다. 학습 환경의 즉시 red 종료 규칙은 유지되어 이전 실기체의 1초 게임 판정과 같지 않다. 훈련은 원본 4096개 지도 bank와 clean-link 모의 카메라 지연/노이즈, 평가에서는 기존 장애 시나리오를 사용한다. 실측 통신 재생/신규 하중 식별은 이 패키지에 추가하지 않았다. `research/latent_ablation/settings.json`에서 보상 계수 설정 가능; 기본값은 실험 후보이며 최적값으로 입증되지 않았다.

## 결과 파일
`research/latent_ablation/runs/main/D_joint/` 안에 checkpoint.pt, training.jsonl, progress.json, evaluation.json, clean_evaluation.json, faults_evaluation.json. 학습 로그에는 path_mae_mm, path_rmse_mm, path_over35_pct 추가. 평가에는 순서 기반 활성 선분 거리의 MAE/RMSE/P95(1mm 히스토그램 근사)/max/35mm 초과율. 복구 재계획 시 현재 경로를 기준으로 계산하며 실패 trial 포함, 전체 구간의 시간을 강제 추종하는 metric은 아님. 목표 도달률 및 낙상/접촉률과 함께 비교한다. 1m 초과 histogram은 1m bin에 합산. 원본 baseline의 과거 평가 자료는 reference 폴더에 별도 보관하며 새 지표와 직접 비교하려면 05_BASELINE.bat 실행.

## 검증 한계
제작 환경은 CPU-only PyTorch이며 MuJoCo/Warp/CUDA 미설치. CPU 체크포인트 일치, 모델 forward/backward, 경로 수식 테스트와 Python 구문 검사를 수행. 실제 GPU 학습 및 Windows 실행은 미검증이므로 반드시 setup/check/smoke부터 실행. 설치 버전은 업로드 원본 환경에 맞췄고 다른 PC의 GPU/드라이버 호환 여부는 직접 확인해야 한다. 새 모델 성능이 좋아졌다는 실험 결과는 아직 없다. 펌웨어, P1, 실제 로봇 제어 및 개인 Wi-Fi 키는 포함하지 않음. snapshot의 maps_p1_mujoco 폴더명은 원래 경로 이름일 뿐 P1 신경망 적용이 아님.
