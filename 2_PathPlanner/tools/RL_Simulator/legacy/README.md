# KKWAK Map RL Simulator — 학습 및 사용 가이드

## 1. 목적과 현재 상태

이 도구는 실제 로봇 대신 5×5 LED 격자 환경에서 경로 계획 정책을 학습하고 평가하기 위한 기존 팀 프로젝트의 시뮬레이터이다. 물자를 모두 수집한 뒤 기지에 복귀하는 정책을 PPO로 학습하는 것이 목적이다. 모터 제어나 물리 기반 보행 시뮬레이션과는 구분된다.

**현재 보관본은 불완전하다.** 환경 코드 일부와 평가 진입점, Windows 배치 파일, 과거 학습 결과 JSON은 있지만 GUI, PPO 학습 진입점, 핵심 PyTorch PPO 구현, 체크포인트 및 변환 코드가 누락되어 있다. 따라서 아래 학습 명령은 원본 복구 후 사용할 절차이며 현재 폴더만으로는 실행할 수 없다. 상위 PathPlanner의 기존 NPZ 추론은 별도로 실행 가능하다.

## 2. 구성 요소

| 경로 | 역할 |
|---|---|
| `led_rl/constants.py` | 맵 색상, 행동 번호 및 이동 방향 정의 |
| `led_rl/env.py` | CPU 격자 환경, 초기화, 행동 적용, 보상 및 종료 처리 |
| `led_rl/map_generator.py` | 임무 수행 가능한 랜덤 맵 생성 |
| `led_rl/device.py` | PyTorch CPU/CUDA 선택 및 CUDA 행렬곱 검사 |
| `led_rl/numpy_nn.py` | NumPy MLP, 역전파, Adam, NPZ 저장 유틸리티 |
| `led_rl/tensor_eval.py` | 병렬 환경에서 정책 평가, 성공률·보상·경로 길이 계산 |
| `led_rl/torch_controller.py` | 별도의 waypoint 제어 MLP 지도학습; 경로 PPO 학습기가 아님 |
| `scripts/evaluate_gpu.py` | PyTorch 체크포인트 평가 CLI |
| `run_windows.bat` | 학습된 모델로 GUI 실행하는 Windows 래퍼 |
| `resume_gpu.bat` | 기존 체크포인트 추가 학습 래퍼 |
| `benchmark_gpu.bat` | GPU 벤치마크 래퍼 |
| `artifacts/collect_all_run/run_config.json` | 과거 GPU 학습 설정 |
| `artifacts/collect_all_run/best.json` | 과거 최우수 평가 결과 |
| `README_KO.md`, `docs/IMPLEMENTATION_STATUS.md` | 기존 버전 사용 및 검증 기록 |
| `tests/` | 환경, 정책, 제어 및 학습 관련 테스트 |

## 3. 학습 원리

### 3.1 환경과 신경망

맵은 5×5 배열이며 빨강은 위험 지역, 파랑은 물자, 초록은 기지이다. `reset()`은 맵과 초기 로봇 상태를 설정하고, `step(action)`은 이동 결과, 다음 관측, 보상, 종료 및 부가 정보를 반환한다. 학습 중 로봇의 위치는 배열 인덱스로 변경되므로 실제 하드웨어가 필요하지 않다.

V6의 관측은 136차원이다. 로봇·기지·위험·물자 위치 각 25개, 방향 4개, 남은 이동 비율 1개, 방문 기록 25개, 이전 행동 5개, 정체 비율 1개를 결합한다. 행동은 위(0), 아래(1), 왼쪽(2), 오른쪽(3), 대기(4)이다. 방향 인덱스와 행동 인덱스는 서로 다르다.

Actor는 136→256→256→5의 MLP로 행동별 logit을 출력하고, Critic은 136→256→256→1로 상태 가치를 추정한다(배포 NPZ 및 과거 설정 기준). 학습 환경의 action mask는 위험 칸, 맵 밖, 물자가 남은 상태의 기지 진입을 제외하며 이동 가능한 경우 대기도 제외한다.

### 3.2 보상

| 상황 | 기본 보상 |
|---|---:|
| 물자 수집 | +30 |
| 마지막 물자 수집 | 추가 +50 |
| 기지 도착 | +200 |
| 물자 수집 전 기지 진입 시도 | -20 |
| 일반 이동 / 재방문 | -1 / -2 |
| 맵 밖 이동 시도 | -20 |
| 위험 칸 진입 / 시간 초과 | -100 |

같은 칸을 세 번째 이상 방문할 경우 추가 감점(-2~ -6)을 적용하며 물자 수집 시 단계별 방문 기록을 초기화한다. 거리 기반 shaping 보상도 더해지므로 실제 누적 점수는 표의 단순 합과 다를 수 있다. 최대 이동 횟수 기본값은 40이다.

### 3.3 가중치를 얻는 방법

PyTorch는 신경망과 자동 미분을 제공하는 라이브러리이고 PPO는 학습 알고리즘이다. CUDA는 GPU에서 연산을 수행하기 위한 실행 환경이다. 별도의 수동 가중치 입력이나 실제 로봇 조작은 필요하지 않다.

1. 랜덤 가중치로 Actor/Critic을 초기화한다.
2. 병렬 가상 맵에서 Actor의 행동을 실행하고 상태·행동·보상·가치·행동 확률을 수집한다(rollout).
3. 미래 보상과 가치 추정으로 advantage를 계산한다.
4. PPO clipping을 포함한 정책 손실과 가치 손실을 계산한다.
5. PyTorch의 역전파와 optimizer로 가중치를 갱신한다.
6. 반복 학습하면서 평가하고 체크포인트를 저장한다.
7. 필요한 경우 전문가 경로 기반 지도학습으로 정책을 미세 조정하고 배포 형식으로 변환한다.

개념 예제(실제 학습 스크립트가 아님):

```python
optimizer.zero_grad()
loss = ppo_loss  # rollout에서 계산한 정책/가치 학습 손실
loss.backward()
optimizer.step()
```

## 4. 과거 학습 기록

`artifacts/collect_all_run/run_config.json` 기준:

| 항목 | 값 |
|---|---:|
| 목표 환경 스텝 | 2,000,000,000 |
| 병렬 환경 | 1,024 |
| 환경당 rollout 길이 | 64 |
| 업데이트당 상태 전이 | 65,536 |
| 미니배치 | 4,096 |
| Epoch | 8 |
| 맵 뱅크 | 8,192 |
| 맵 갱신 주기 | 50 업데이트 |
| 평가 / 체크포인트 주기 | 1,000,000 스텝 |
| 학습 seed | 7 |
| 평가 seed | 20261117 |
| 장치 | CUDA |
| AMP | false |
| Curriculum | false |

한 업데이트에서 1,024×64=65,536개의 경험을 수집하며, 미니배치 4,096개씩 나누어 8 epoch 학습한다. 이는 일반적인 PPO 학습 해석이며 누락된 학습 루프를 직접 검증한 것은 아니다.

`best.json`의 과거 기록: 1,979,777,024 스텝 시점, 500개 평가 맵, 성공률 및 전체 물자 수집률 100%, 평균 12.102스텝, 평균 점수 304.707, 평균 최단경로 초과 0.168스텝, 반복 방문 에피소드 비율 0%. 이 결과는 해당 기록의 평가 결과이지 이번에 재실행한 결과나 현재 배포 NPZ의 성능 보증이 아니다.

## 5. 실행 환경 준비 (원본 복구 후)

`pyproject.toml`은 Python 3.10 이상 3.14 미만, NumPy 2.0 이상, Matplotlib 3.8 이상을 지정한다. 기존 README는 Windows Python 3.12 x64 및 프로젝트 내부 `.venv`를 사용한다. PyTorch는 별도로 설치해야 하며 정확한 CUDA 빌드는 GPU 드라이버와 호환되는 버전을 [공식 설치 안내](https://pytorch.org/get-started/locally/)에서 선택한다.

Windows PowerShell에서 시뮬레이터 폴더로 이동한 뒤:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

공식 안내의 PyTorch 설치 명령을 같은 `.venv` Python에 적용한다. GPU 확인:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
.\.venv\Scripts\python.exe -c "from led_rl.device import resolve_device; print(resolve_device('cuda'))"
```

Conda 환경을 사용해도 되지만 기존 배치 파일은 `.venv\Scripts\python.exe`를 직접 찾으므로 Conda Python으로 실행하려면 배치 대신 해당 Python 명령을 사용해야 한다. 기존 `setup_windows_gpu.bat`는 현재 누락되어 있다.

## 6. 학습 및 GUI 실행 (현재 실행 불가)

아래는 기존 README 및 배치 파일에서 확인한 명령이다. 원본 복구 후 먼저 각 스크립트의 도움말과 짧은 시험 학습을 확인한다.

| 작업 | Windows 명령 (cmd 기준) | 현재 상태 |
|---|---|---|
| 새 학습 | `train_gpu.bat --output-dir artifacts/v6_fresh_2b` | 배치 및 학습 모듈 누락 |
| 기존 정책 이전 | `warm_start_gpu.bat "artifacts\collect_all_100m\best.pt"` | 배치 및 체크포인트 누락 |
| 추가 학습 | `resume_gpu.bat "artifacts\warm_start_01\last.pt"` | 래퍼만 존재 |
| GUI | `run_windows.bat "artifacts\collect_all_run\best.pt"` | GUI 및 모델 누락 |
| GPU 벤치마크 | `benchmark_gpu.bat` | 래퍼만 존재 |

`resume_gpu.bat`의 실제 호출은 다음과 같다(기본 추가 1,000만 스텝):

```powershell
.\.venv\Scripts\python.exe -m scripts.train_ppo_gpu --resume artifacts/warm_start_01/last.pt --timesteps 10000000 --output-dir artifacts/resume_01 --no-curriculum
```

Warm start는 기존 정책을 이전하고 새 가치망 및 optimizer로 학습하는 방식이며 resume은 V6 체크포인트에서 추가 학습하는 방식이다(기존 README 설명). GUI 래퍼는 `simulator_gui.py --device cuda --model <모델>`을 호출한다. GUI 소스가 없으므로 버튼별 사용법은 아직 확인할 수 없다.

## 7. 모델 평가 (원본 복구 후)

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_gpu --model artifacts/collect_all_run/best.pt --device cuda --episodes 500 --seed 20261117 --output artifacts/evaluation_gpu_fast.json
```

평가 CLI 기본값은 2,000 에피소드이다. `--device cpu`로 CPU 평가를 요청할 수 있다. 평가기는 행동 마스크 적용 후 최대 logit 행동을 선택하며 성공률, 전체 물자 수집률, 평균 점수, 이동 횟수, 최단경로 초과, 반복 방문 지표 및 난이도별 결과를 JSON으로 저장한다. 현재는 `led_rl.torch_ppo`가 없어 import 단계에서 실패한다.

## 8. 체크포인트와 배포 모델

`.pt`는 PyTorch 학습/평가용 체크포인트이고 `.npz`는 NumPy 배열을 저장하는 배포 형식이다. 기존 PathPlanner는 `../../models/ppo_policy_v6_universal_unlocked.npz`를 읽는다. NPZ의 메타데이터는 `led-torch-ppo-v1` 및 전문가 지도학습 미세 조정을 기록하지만 실제 변환 스크립트와 원본 PT는 없다.

일반적인 변환은 학습된 Linear 층의 weight를 CPU NumPy 배열로 옮기고, PyTorch의 (출력, 입력) 배열을 배포 코드의 (입력, 출력) 배열로 전치하여 편향과 함께 저장하는 방식이다. 실제 PPO 변환은 원본 exporter를 확보해 검증해야 한다. `torch_controller.py`의 NPZ 저장은 별도 제어 모델용이므로 PPO 변환에 사용하면 안 된다.

배포 모델 교체 전 기존 파일을 보존하고 새 모델을 상위 `models/`에 별도 이름으로 저장한 뒤 `../../config/planner.json`의 `model` 경로를 수정한다. 상위 모듈에서 독립 테스트 및 동일 맵 결과 비교를 수행한다. 학습 환경은 모든 물자 수집 전 기지 진입을 잠그지만 배포 unlocked 정책은 조기 기지 진입을 허용하므로 두 환경의 성공 정의를 구분한다.

## 9. 원본에서 복구해야 할 파일

| 누락 파일 | 확인 근거 |
|---|---|
| `setup_windows_gpu.bat`, `train_gpu.bat`, `warm_start_gpu.bat` | 기존 README 및 배치 참조 |
| `simulator_gui.py` | GUI 래퍼 및 테스트 import |
| `scripts/train_ppo_gpu.py`, `scripts/benchmark_gpu.py` | 배치 실행 대상 |
| `led_rl/torch_ppo.py`, `tensor_env.py`, `difficulty.py`, `performance.py` | 평가 및 테스트 import |
| `led_rl/encoding.py`, `rules.py`, `grid_utils.py`, `controller_mlp.py`, `cv_adapter.py` | 환경 및 테스트 import |
| `artifacts/collect_all_run/best.pt`, 필요한 `last.pt` | GUI/평가/재개 입력 |
| 전문가 미세 조정 및 PPO NPZ exporter | 모델 메타데이터; 실제 파일명 미확인 |
| `사용방법_GPU.md` 및 기타 설치/학습 자산 | 기존 README 참조 |

가능하면 원본 시뮬레이터 전체를 확보해 비교한다. 상위 `core/led_rl`에 이름이 같은 파일이 있어도 학습용 버전과 동일하다고 가정해 덮어쓰지 않는다. 위 목록은 현재 확인된 최소 누락 항목이며 복구 후 추가 의존성을 검사해야 한다.

## 10. 검증 상태

이번 보관본에서 상위 PathPlanner 단위 테스트 3개는 통과했다. 시뮬레이터 평가 CLI는 누락 모듈로 실행되지 않았다. GPU 학습, GUI, 체크포인트 재개, NPZ 변환 및 실물 로봇은 이번에 검증하지 않았다. 기존 `docs/IMPLEMENTATION_STATUS.md`의 테스트 결과는 과거 원본의 기록이다.

## 실행 가능한 교육용 복구판

[recovered/README.md](recovered/README.md)를 참고한다. 기존 누락 파일을 대체하는 별도 구현이며 기존 기록은 보존한다.
