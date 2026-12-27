# KKWAK — PathPlanner

## 빠른 시작

```powershell
python -m pip install -r requirements.txt
python main.py
python tools/RL_Simulator/simulator.py
```

직접 학습하려면 `python -m pip install -r tools/RL_Simulator/requirements.txt` 후 `python tools/RL_Simulator/train.py --updates 100 --envs 16 --steps 64 --device cpu --out runs/first`를 실행한다. 기존 모델은 덮어쓰지 않는다. 누락된 원본 도구는 `tools/RL_Simulator/legacy/`에 참고용으로 보존했다.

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
| core/map_routes.py | 시험 맵 및 물리 좌표 변환 도우미 |
| core/led_rl/constants.py | 색상과 행동 인덱스 |
| core/led_rl/policy.py | NPZ 추론, 배포 행동 마스크 및 경로 생성 |
| core/led_rl/environment.py | V6 학습 환경 및 보상 |
| core/led_rl/encoding.py | V6 136차원 상태 벡터 |
| core/led_rl/rules.py | V6 거리 기반 보상 보조 |
| core/led_rl/map_generator.py, grid_utils.py | 맵 생성 및 격자 유틸리티 |
| core/led_rl/planner.py | 경로 결과 자료형 |
| reference/legacy_core/ | 리팩토링 전 원본 보관 (실행 경로에서 제외) |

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

예를 들어 물자 수집 +30, 마지막 물자 추가 +50, 임무 완료 +200, 이동 -1, 재방문 -2, 산불 및 시간 초과 -100이다. BFS 거리 기반 보상과 방문 이력도 사용한다. 정확한 규칙은 environment.py 및 rules.py에 있다.

### 5.1 가중치를 만드는 도구
배포 NPZ의 `source_format`은 `led-torch-ppo-v1`이다. 따라서 PyTorch 기반 학습 모델에서 내보낸 형식임을 강하게 뒷받침한다. 실제 학습 진입점과 변환 스크립트는 현재 ZIP에 없다. `tools/RL_Simulator/`에 기존 시뮬레이터 일부가 추가되었으나 학습 진입점과 변환 스크립트는 여전히 누락되어 있다. `reference/legacy_core/led_rl/numpy_ppo.py`는 별도 NumPy PPO 구현이며 현재 배포 가중치 생성에 사용했다고 단정할 수 없다.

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

현재 시뮬레이터에는 과거 설정과 평가 기록이 있지만 `scripts/train_ppo_gpu.py`, `led_rl/torch_ppo.py`, `simulator_gui.py`, `best.pt` 등이 없다. 따라서 원본 학습의 정확한 재현은 불가능하다. 별도의 교육용 복구판은 GUI와 신규 PPO 학습을 제공한다. 기존 NPZ를 사용하는 상위 추론에는 영향을 주지 않는다.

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

본 모듈은 기존 팀 프로젝트의 모델과 알고리즘을 보존하여 재구성한 것이다. 기존 학습 기여와 이번 모듈화 작업은 구분한다. 이번 리팩토링에서는 V6 실행 경로를 단일화하고 구버전은 reference/legacy_core에 보관했다. 기존 모델 가중치와 배포 경로 알고리즘은 유지했다. 단위 테스트 3개 및 고정 난수 맵 100개의 전체 출력 비교를 통과했다. CPU PPO 2회 업데이트를 확인했다. GUI, CUDA, 장시간 수렴 및 실물 연동은 미검증이다. 기존 내부 import 경로를 직접 사용하는 외부 프로그램은 새 경로로 수정해야 한다.

## 복구된 학습 시뮬레이터

[교육용 복구판 사용 설명서](tools/RL_Simulator/README.md) — 기존 모델 시각화 및 PyTorch PPO 신규 학습. 원본 GPU 학습 코드와는 구분한다.

## 6. 학습 데이터는 어디에서 오는가? (초보자 실습)

이미지 분류와 달리 정답 경로 파일을 미리 만들 필요가 없다. `MapGenerator.generate()`가 시작점, 목표점, 빨간 장애물 1~6개, 파란 물자 1~3개(환경 기본값)를 무작위 배치한다. `grid_utils.reachable()`은 BFS로 시작점에서 목표점까지 연결되는지 확인한다. 단, 이 검사는 모든 물자 수집 가능성이나 40스텝 내 완료를 보장하지 않으며 잠긴 목표도 통과 가능한 것으로 본다.

```mermaid
flowchart TD
 A[랜덤 맵 생성] --> B[BFS 연결성 검사]
 B --> C[환경 reset 및 136차원 상태]
 C --> D[Actor가 행동 확률 계산]
 D --> E[행동 마스크 및 확률 샘플링]
 E --> F[환경 step: 다음 상태와 보상]
 F --> G[Rollout 저장]
 G --> H[Critic 및 GAE 계산]
 H --> I[PPO loss와 역전파]
 I --> C
```

학습 데이터의 한 행은 개념적으로 `(현재 상태, 행동, 보상, 다음 상태, 종료 여부, 기존 행동 log probability, 가치 추정, 행동 마스크)`이다. 실제 구현은 다음 상태를 다음 반복의 관측으로 전달하고 배열 X/M/A/L/V/R/D에 필요한 항목을 저장한다. 16개 환경 × 64스텝 = 업데이트당 1024개 전이를 모으며, 100 업데이트면 102400개다. 매 업데이트 새로운 정책으로 경험을 수집한다. 정답 행동 라벨 CSV는 생성하지 않는다.

### BFS, 다익스트라, A*의 역할

| 알고리즘 | 현재 코드에서 역할 |
|---|---|
| BFS | 맵 연결성 검사, 가장 가까운 남은 물자(없으면 목표)까지 거리 기반 보상 |
| 다익스트라 | 현재 학습 루프에서 사용하지 않음 |
| A* | `astar_path()` 평가용 유틸리티; PPO 행동을 대신 선택하지 않음 |
| Floyd–Warshall | `distance_tables()` 거리표 유틸리티; 현재 CPU 학습 루프에서는 호출하지 않음 |

`potential()`은 음수 거리와 남은 물자 수를 사용하며 실제 보상에 `0.5 × (0.99 × 다음 potential − 현재 potential)`을 더한다. 따라서 BFS는 좋은 방향에 보상 신호를 주지만 정답 행동을 직접 지정하지 않는다. 모든 물자를 거치는 최단 경로 교사를 만들려면 (위치, 수집한 물자 집합)을 상태로 확장해 BFS 등을 적용할 수 있다. 이는 현재 구현에는 없는 별도 지도학습 방식이다.

기존 NPZ 메타데이터에는 `full-logit shortest-path expert supervised training`이 기록되어 있다. 최단 경로 전문가를 이용한 지도학습 미세조정의 흔적이지만, 유실된 원본 때문에 정확한 탐색 알고리즘과 데이터 생성 방식은 확인할 수 없다. 역사적 19.8억 전이 기록과 NPZ 내부 49,348,608 전이 기록의 연결 관계도 미확인이다.

### 학습 전후 비교 실습

1. GUI에서 기존 모델로 Step을 눌러 행동 확률과 보상을 확인한다.
2. `python tools/RL_Simulator/train.py --updates 30 --envs 16 --steps 64 --device cpu --out runs/first`로 30,720 전이를 학습한다.
3. GUI Load NPZ로 `runs/first/initial.npz`와 `latest.npz`를 같은 맵에서 비교한다. Reset은 맵을 유지한다.
4. `metrics.csv`의 성공률과 평균 보상을 확인한다. 완료된 학습 에피소드 기준이며 독립 평가 점수는 아니다.
5. 별도 검증 맵에서 평가한 후에만 배포 가중치 변경을 고려한다.

PPO 참고: https://spinningup.openai.com/en/latest/algorithms/ppo.html

## 7. 추가 검증 (2026-12-27)

Linux CPU 환경(PyTorch 2.10.0+cpu)에서 기존 단위 테스트 3개, CLI 샘플, Tkinter 가상 디스플레이에서 GUI 초기화/Step/Run/Stop/Reset, 30회 PPO 업데이트 및 NPZ 로딩을 확인했다. 동일한 랜덤 맵 200개(seed 20261227)에서 결정적 행동으로 비교한 결과:

| 모델 | 학습 규칙 임무 완료 | 배포 규칙 임무 완료 | 격자 경로 안전 |
|---|---:|---:|---:|
| 기존 NPZ | 161/200 | 160/200 | 200/200 |
| 신규 초기 가중치 | 5/200 | 3/200 | 200/200 |
| 신규 30 업데이트 | 144/200 | 74/200 | 200/200 |

배포 규칙은 조기 목표 진입을 허용하므로 학습 규칙보다 완료율이 낮을 수 있다. 안전은 격자 인접성과 장애물 회피만 뜻하며 실물 안전을 보장하지 않는다. 랜덤 맵 중 임무 불가능 맵이 포함될 수 있어 이 결과는 최적 경로 대비 성능이 아니다. 기존 500맵 100% 기록은 다른 역사적 평가이며 이번 결과로 재현되지 않았다. Windows, CUDA, 실물 통합 및 장시간 수렴은 미검증이다. 이번 추가 검증에서는 알고리즘과 기존 가중치를 수정하지 않았다.
