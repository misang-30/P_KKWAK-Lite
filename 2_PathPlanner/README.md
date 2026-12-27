# KKWAK — PathPlanner

## 1. 목적
Vision에서 인식한 5×5 LED 맵과 로봇의 위치·방향을 받아 이동 경로를 생성한다. 파란 물자를 수집하고 빨간 위험 칸을 피하며 초록 기지로 이동하는 것이 임무다. 이 모듈은 모터를 제어하지 않는다.

## 2. 실행
Python 3.10 이상 환경에서 이 폴더로 이동한다.

```bash
python -m pip install -r requirements.txt
python main.py
python -m unittest discover -s tests -v
```
다른 맵은 `python main.py --map tests/sample_map.json --output output/planned_route.json`처럼 지정한다. 입력은 독립 테스트용 인터페이스이며 기존 Vision의 출력 계약과 동일하다고 가정하지 않는다.

## 3. 파일 구성
| 파일 | 역할 |
|---|---|
| main.py | JSON 입력 및 결과 저장 |
| path_planner.py | 원본 정책 호출, 입력 검사, 임무 완료 여부 계산 |
| config/planner.json | 모델 경로, 최대 40스텝, 결정적 추론 설정 |
| core/map_routes.py | 원본 시험 맵 로딩 및 격자-물리 좌표 변환 도우미; 독립 실행에는 미사용 |
| core/led_rl/constants.py | 색상과 행동 인덱스 |
| core/led_rl/policy_unlocked.py | 실제 배포 정책의 경로 생성, 행동 마스킹 및 경로 검사 |
| core/led_rl/policy_v6_hotfix.py | NPZ 모델 로딩 및 NumPy 신경망 추론 |
| core/led_rl/v6_hotfix_env.py | 격자 상태 전이, 보상 및 종료 조건 |
| core/led_rl/v6_hotfix_encoding.py | 136차원 상태 벡터 생성 |
| core/led_rl/v6_hotfix_rules.py | BFS 기반 보상 보조 및 거리 테이블 |
| core/led_rl/map_generator.py, grid_utils.py | 가상 맵 생성 및 격자 유틸리티 |
| core/led_rl/planner.py | 경로 결과 자료형 및 기존 NumPy 정책 실행 |
| core/led_rl/numpy_ppo.py, numpy_nn.py | 기존 NumPy 기반 PPO 및 신경망 학습 구현; 배포 모델의 실제 학습 진입점은 아님 |
| core/led_rl/env.py, encoding.py, rules.py | 기존 환경 및 상태 표현 |
| core/led_rl/controller_mlp.py, cv_adapter.py, visualization.py | 원본 보조 모듈; 독립 실행에는 미사용 |
| tools/RL_Simulator/ | 기존 LED 맵 학습 도구 및 과거 학습 기록 (일부 원본 누락) |
| models/*.npz | 기존 학습 모델, 변경하지 않음 |
| tests/ | 예시 맵 및 단위 테스트 |
| reference/ | 원본 drive 및 runtime 설정 보존; 독립 실행 대상 아님 |

## 4. 맵과 신경망 입력
맵은 행·열 인덱스가 0~4인 5×5 배열이다. 색상 코드는 UNKNOWN=-1, OFF=0, RED=1, WHITE=2, GREEN=3, BLUE=4이다. 방향은 위=0, 오른쪽=1, 아래=2, 왼쪽=3이다. 행동 인덱스는 위=0, 아래=1, 왼쪽=2, 오른쪽=3, 대기=4로 방향 인덱스와 다르다.

| 상태 특징 | 차원 |
|---|---:|
| 로봇 위치, 초록, 빨강, 파랑 (각 25) | 100 |
| 방향 one-hot | 4 |
| 남은 이동 비율 | 1 |
| 단계별 방문 횟수 | 25 |
| 이전 행동 one-hot | 5 |
| 정체 비율 | 1 |
| 합계 | 136 |

Actor는 136 → 256 → 256 → 5 구조의 MLP이며 은닉층 활성화는 tanh이다. 각 층은 xW+b를 계산한다. 마지막 5개 값은 행동별 logit이다. 배포 정책은 불법 행동의 logit을 제외하고 가장 높은 값을 선택한다. 상태를 갱신하며 반복하면 경로가 된다.

## 5. 학습은 어떻게 하는가?
강화학습은 정답 경로를 매번 주는 대신 가상 환경에서 행동하고 받은 보상을 이용해 신경망 가중치를 변경하는 방식이다. 환경은 `reset()`으로 맵과 로봇을 초기화하고 `step(action)`으로 이동, 보상, 다음 상태, 종료 여부를 반환한다. PPO는 여러 환경의 상태 전이를 모아 Actor와 Critic을 업데이트한다. Critic은 미래 누적 보상을 추정하고, Actor는 유리한 행동의 확률을 높인다. PPO clipping은 정책이 너무 크게 변하지 않도록 제한한다.

예를 들어 물자 수집 +30, 마지막 물자 추가 +50, 임무 완료 +200, 이동 -1, 재방문 -2, 산불 및 시간 초과 -100이다. BFS 거리 기반 보상과 방문 이력도 사용한다. 정확한 규칙은 v6_hotfix_env.py 및 v6_hotfix_rules.py에 있다.

### 5.1 가중치를 만드는 도구
배포 NPZ의 `source_format`은 `led-torch-ppo-v1`이다. 따라서 PyTorch 기반 학습 모델에서 내보낸 형식임을 강하게 뒷받침한다. 실제 학습 진입점과 변환 스크립트는 현재 ZIP에 없다. `tools/RL_Simulator/`에 기존 시뮬레이터 일부가 추가되었으나 학습 진입점과 변환 스크립트는 여전히 누락되어 있다. `numpy_ppo.py`는 별도 NumPy PPO 구현이며 현재 배포 가중치 생성에 사용했다고 단정할 수 없다.

일반적인 PyTorch 학습 흐름은 신경망 초기화 → 환경에서 rollout 수집 → PPO 손실 계산 → `loss.backward()` → optimizer 갱신 → 반복 → 학습 가중치 저장 → NumPy 배열로 변환 및 NPZ 저장이다. 이는 설명용 흐름이며 원본 학습 스크립트의 정확한 명령은 아니다.

### 5.2 실제 모델 메타데이터
| 항목 | NPZ 저장값 |
|---|---|
| Actor | 136, 256, 256, 5 |
| Critic | 136, 256, 256, 1 |
| learning rate | 0.0002 |
| gamma / GAE lambda | 0.99 / 0.95 |
| clip range | 0.15 |
| entropy / value coefficient | 0.02 / 0.5 |
| rollout_steps / epochs / minibatch | 1024 / 8 / 128 |
| total_steps | 49,348,608 |
| ruleset | collect-all-blue-history-v2 |
| fine-tune method | V6 universal, full-logit shortest-path expert supervised training |

이 값들은 현재 파일의 메타데이터이며 전체 학습 누적량이나 실제 GPU 학습 설정과 동일하다고 단정하지 않는다. 기존 보고서의 약 19.8억 전이 및 병렬 학습 설정과 차이가 있으므로 원본 학습 로그를 확인해야 한다.

### 5.3 가중치란?
Actor의 W0(136×256), W1(256×256), W2(256×5)와 각 편향은 학습으로 얻은 수치 배열이다. 총 Actor 파라미터는 102,149개다. NPZ에는 Critic 배열도 있지만 배포 추론은 Actor만 읽는다. 추론에는 PyTorch나 GPU가 필요하지 않으며 NumPy로 행렬곱을 수행한다.

## 6. 중요한 배포 규칙
학습 환경과 배포 환경은 다르다. `policy_unlocked.py`는 파란 물자가 남아 있어도 초록 진입을 허용하며 `goal_early`로 종료한다. 원본 `success`는 이 경우에도 참일 수 있다. 새 인터페이스는 이를 보존하고 별도 `mission_complete`로 모든 파란 칸 방문과 안전한 기지 도착을 확인한다. `safe`는 격자상의 기하학적 안전성이지 실제 하드웨어 안전 인증이 아니다.

## 7. 검증 및 남은 작업
독립 실행 예시와 단위 테스트 3개(정상 경로, 미완료 임무, 잘못된 맵)를 통과했다. 기존 drive의 실제 위치 보정, `safe_replan`, `avoid_stalled_step`, 실시간 경로 추종 및 통신은 아직 이식하지 않았다. 기존 Studio와 동일 맵 비교 및 실물 검증도 남아 있다. `reference/`의 원본 파일은 독립 실행하지 않는다.

## 8. RL Simulator 사용 및 학습

상세 설치, 학습, 평가, 가중치 변환 및 누락 파일 목록은 [RL Simulator 사용 가이드](tools/RL_Simulator/README.md)를 참고한다.

```text
2_PathPlanner/
├── config/
├── core/
├── models/
├── tools/
│   └── RL_Simulator/   # 학습 도구 및 과거 결과
├── output/
├── reference/
├── tests/
├── main.py
└── path_planner.py
```

학습 흐름: 가상 맵 생성 → 상태/행동/보상 수집 → PyTorch PPO 가중치 갱신 → PT 체크포인트 저장 → 전문가 미세 조정 및 NPZ 변환 → PathPlanner 추론.

현재 시뮬레이터에는 과거 설정과 평가 기록이 있지만 `scripts/train_ppo_gpu.py`, `led_rl/torch_ppo.py`, `simulator_gui.py`, `best.pt` 등이 없다. 따라서 현재 보관본만으로 재학습이나 GUI 실행은 불가능하다. 기존 NPZ를 사용하는 상위 추론에는 영향을 주지 않는다.

### 8.1 확인된 과거 학습 기록

| 항목 | 시뮬레이터 기록 |
|---|---:|
| 목표 학습 스텝 | 2,000,000,000 |
| 최우수 평가 시점 | 1,979,777,024 |
| 병렬 환경 / horizon | 1,024 / 64 |
| 미니배치 / epoch | 4,096 / 8 |
| 맵 뱅크 / 갱신 주기 | 8,192 / 50 업데이트 |
| 평가 맵 수 / 성공률 | 500 / 100% |
| 평균 이동 횟수 | 12.102 |

출처: `tools/RL_Simulator/artifacts/collect_all_run/run_config.json`, `best.json`. 이 기록은 현재 NPZ의 메타데이터(49,348,608 스텝)와 다르며 동일 체크포인트에서 파생되었다는 증거는 아직 없다.

### 8.2 모델 적용

원본 학습 및 변환 코드 복구 후 생성한 NPZ는 기존 모델과 다른 이름으로 `models/`에 저장하고 `config/planner.json`의 `model` 값을 수정한다. `python main.py` 및 단위 테스트로 확인한다. 기존 모델은 보존한다.

## 9. 기여 및 검증 범위

본 모듈은 기존 팀 프로젝트의 모델과 알고리즘을 보존하여 재구성한 것이다. 기존 학습 기여와 이번 모듈화 작업은 구분한다. 이번 ZIP에서는 README 두 개만 변경했으며 알고리즘과 가중치는 수정하지 않았다. 상위 단위 테스트 3개를 재실행하여 통과했으나 시뮬레이터 평가 CLI는 누락 모듈 때문에 실행되지 않았다.
