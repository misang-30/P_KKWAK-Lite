# KKWAK 독립 잠재공간 제거 연구

## 설치와 실행

압축을 기존 프로젝트 루트 `D:\kkwak\kkwak_AI_REAL_simulation`에 풀면 `research\latent_ablation`만 생성됩니다. 기존에 같은 폴더가 있으면 덮어쓰지 말고 기존 연구 폴더를 백업하십시오. 기존 프로젝트 `.venv\Scripts\python.exe`만 재사용하며 패키지 설치/삭제, 펌웨어 작업, 로봇 연결을 하지 않습니다. 실기체/기존 시뮬레이터와 동시에 실행하지 않는 것을 권장합니다(GPU, 파일 변경 감시). 다음 명령을 CMD에서 실행하십시오.

```bat
cd /d D:\kkwak\kkwak_AI_REAL_simulation\research\latent_ablation
RUN_RESEARCH.bat check
RUN_RESEARCH.bat smoke --variant E --mode joint
RUN_RESEARCH.bat run
```

`check`는 CPU 모델/체크포인트 검사와 CUDA/패키지 확인을 합니다. `smoke`는 별도의 runs/smoke에 200 transitions, 10 worlds, warm 1 epoch, 각 평가 12 trials × 2초의 연결 시험을 실행합니다. 성공률 판단용이 아닙니다. `run`은 runs/main에 14개 실험을 순서대로 실행합니다. 중단은 다른 CMD에서 `STOP_RESEARCH.bat` 실행(현재 PPO update 후 checkpoint, 평가 도중에는 현재 평가 suite 끝까지 진행할 수 있음). 재개는 동일한 `RUN_RESEARCH.bat run`. `RUN_RESEARCH.bat status`로 확인. 오류 발생 시 같은 명령 재실행; 강제 종료 후 active.lock이 남으면 다른 연구 프로세스가 없는지 확인한 뒤 runs/active.lock만 삭제하십시오. 학습 중인 프로젝트 본체의 STOP_KKWAK.bat는 사용하지 마십시오.

## 실험 설정

- A=현재 62, B=원본38(목표 미제공), C=문맥24, D=원본+압축 전 문맥110, E=압축 전 문맥72, F=원본+scene102, G=이력+scene216. 모두 8 출력, Controller hidden 128×128, critic hidden128.
- 각 frozen/joint, 각각 정확히 10,000,000 시뮬레이터 transitions(병렬 world 수 합산), seed 20261211 하나. 14회, 총 140,000,000 transitions. invalid camera transition도 물리 transition에는 포함되나 PPO loss에서 제외하며 valid 수 기록.
- B/F/G에는 표현계층이 없으므로 frozen/joint는 동일 조건의 반복이다. 실질적으로 11개 구조/학습 조건 + 중복 3개이며 독립 seed 반복이 아님. 공동학습은 Actor 표현층+Controller+Critic이고 Observer와 exploration log_std는 전 실험 고정.
- A는 실제 제공된 latest_pair의 가중치 그대로 시작; B~G의 새 head는 실제 Observer 로그 3291개 이력 × 합성 목표 4방향에서 Teacher의 action과 value를 25 epoch 모방. 6648 train / 6516 heldout. 최초 Warm Start와 PPO 단계는 별도 기록. 이는 동일 입력/학습 budget 비교이지 처음부터 무작위 초기화한 아키텍처 비교가 아니다. anchor regularizer 0.9를 모든 모델에 동일 사용. B는 외부 목표가 없는 진단용 음성 대조군이며 F/G가 공정한 목표 제공 대조군.
- 물리: 제공된 R2.4 기반 WarpRoutes + MG90S V6, fused CUDA, 40ms control, 10ms physics chunks, 실제 기구 XML/mesh/모터 모델 복사본. 학습은 clean link + 모의 지연/노이즈 카메라 관측, 관절 등 true state를 Actor에 직접 주지 않음. truth는 reward/종료에만 사용. Observer는 동일한 원본 checkpoint 고정. R2.8 평가 로직은 snapshot에 복사. 학습은 기존 WarpRoutes 보상/종료(중간 도달40mm, camera 최종60mm)이고 평가 기준은 R2.8 35mm로 서로 다름.
- PPO clip=.12, gamma=.985, lambda=.93, critic=.4, anchor=.9, KL=.02 rollback, lr=.00002, AdamW, 2 epochs/update. joint에서 VAE loss .02 추가, frozen은 feature cache 사용. 동일 보상 및 map bank. GPU 기본6000 worlds, 16 control ticks/rollout, allocation OOM 시 절반으로 재시도. 마지막 잔여 4000 transitions는 4000 worlds의 1 tick으로 처리해 정확한 스텝 수 유지. 런타임 OOM은 이전 체크포인트 보존, 자동 중단. 동일 world 수를 쓸 때 가장 비교 가능하며 OOM fallback 시 world 수 차이를 기록. `--worlds 500`으로 시작할 수 있지만 이미 만든 main checkpoint와 설정 다르면 거부하므로 새 연구 폴더 복사본에서 실행하십시오.
- Training map bank 4096개, 새 평가 board key(회전/반사 포함)를 제외. R2.8 virtual-time clean 120 trials + faults 120 trials/모델, 각각 65초 상한. EXAM/EXPERT + 랜덤 BFS route. 고정 eval seed 92061211. fault는 camera, wifi, compound, repeat_camera. 실제 마커 이미지/실제 UDP/실기체 동등성 검증 아님. EXAM/EXPERT는 기존 Teacher가 경험했을 수 있음. 랜덤 평가 지도는 이번 PPO bank에 없지만 원래 Teacher의 전체 훈련 이력과 비교하지 못함. 공유 RNG/rolling slots로 개별 trial의 물리 난수 순서는 모델에 따라 달라질 수 있음.
- 총 평가 3360 trials. 최종 goal, fault-complete center pass, map violation, fall, p95 center error 등 결과를 동일한 정의로 기록. 발 접촉은 보조 지표. 시뮬레이터의 reward, 실제 final distance와 학습 성공률을 혼동하지 말 것. 1 seed이므로 유의성/일반성 확정 불가.

## 결과 파일

```
runs/main/A_frozen/ ... G_joint/
  training.jsonl        # update별 학습 성능과 valid/episodes
  progress.json        # 현재 progress
  training_bank.json   # 지도 구성 audit
  checkpoint.pt        # 연구 전용 schema, 실기체에 로드 불가
  clean_evaluation.json
  faults_evaluation.json
  evaluation.json
runs/main/comparison.csv  # 완료 모델 비교
runs/main/comparison.json
runs/main/original_before.json
runs/main/original_integrity.json
```

체크포인트는 5 update마다 및 종료 시 저장. 재개 시 weights, optimizer, transition count를 복구하고 simulator/camera rollout은 새로 초기화되므로 bitwise resume는 아님. 장애로 인해 최근 5 update 미만의 학습이 유실될 수 있고 JSONL에는 재시도 update가 남을 수 있음. 평가 중 중단하면 해당 미완료 평가를 재시도. 원본과 가중치에는 쓰지 않음.

## 격리 방식 및 제한

`snapshot`에는 이전 대화에서 확보한 프로젝트 소스와 R2.8 평가 파일의 고정 복사본을 포함했다. 로컬에서 이후 변경된 프로젝트 소스와 자동 동기화하지 않는다. initial_weights는 제공받은 latest_pair 및 오프라인 log sample. manifest 검증, 명시적 sys.path, 연구 전용 cwd/output, Python audit hook의 프로젝트 원본 쓰기 및 socket connect/bind 차단, 원본 SHA256 전후 비교를 적용했다. 감사 대상은 app/sim/kkwak_core/firmware/config/tools 및 주요 root 파일(venv/cache와 일반 runs 로그 제외, runs의 .pt/.npz 포함). 이것은 OS 수준 보안 sandbox가 아니며 native extension의 외부 쓰기까지 절대적으로 차단하지는 못한다. 기존 .venv는 읽기 공유; GPU 사용량/성능에 영향 가능. 연구 전용 파일 외의 production 수정은 필요하지 않다.

## 현재 검증 수준

- CPU: 7개 variant shape, baseline A exact output 일치, 14개 조건의 PPO 역전파/표현층 고정 여부, E warm 1 epoch, 4096 map bank/eval 42 keys 중복 0. `CPU_TEST_RESULTS.txt`, `MAP_TEST_RESULTS.txt` 참조.
- CPU PPO test는 KL rollback을 피하도록 lr=2e-6의 합성 mini-rollout으로 실시한 단위검사이다. 실제 학습 lr=2e-5이며 성능 증명 아님.
- 현재 제작 환경에는 CUDA, MuJoCo, Warp가 없다. GPU 실행과 Windows BAT 실동작은 현장 PC에서 smoke 실행으로 확인해야 한다. 이 패키지에 1.4억 학습 결과는 포함하지 않는다. `check` 이후 `smoke` 성공 여부를 확인하고 본실험 실행할 것.

## 실시간 연구 대시보드 (Dashboard R1)

기존 연구를 중단한 상태에서 Dashboard 업데이트 ZIP을 **프로젝트 루트**에 압축 해제하십시오. 연구 폴더 내 `engine.py`, `run.py`, `RUN_RESEARCH.bat`, `README.md` 등만 업데이트되며 `runs/`, 기존 연구 체크포인트, snapshot, initial_weights, 기존 실기체 및 시뮬레이션 파일은 건드리지 않습니다. 완전히 새로 설치할 때는 전체 Dashboard 포함 ZIP을 사용하십시오.

```bat
cd /d D:\kkwak\kkwak_AI_REAL_simulation\research\latent_ablation
RUN_DASHBOARD.bat
```

`RUN_RESEARCH.bat dashboard`도 같은 기능입니다. 기본 브라우저에 `http://127.0.0.1:8765/`가 열립니다. 자동으로 열리지 않으면 해당 주소를 브라우저에 직접 입력하십시오. 포트가 이미 사용 중이면 `RUN_DASHBOARD.bat --port 8766`을 실행하십시오. 기존 `.venv`와 Python 표준 라이브러리만 사용하므로 대시보드용 패키지 설치는 필요하지 않습니다.

대시보드에서 **GPU 테스트**를 누르면 E/joint의 기존 200-step smoke를 별도 폴더에서 실행합니다. 성공 후 **전체 학습 / 재개**로 14개 본 실험을 순차 실행합니다. **안전 중단**은 연구 전용 STOP_REQUESTED를 작성하고, 현재 PPO update 또는 평가 suite 종료 후 체크포인트를 보존합니다. Warm start 중에는 해당 단계가 끝난 뒤 중단됩니다. 브라우저 탭을 닫아도 학습 프로세스는 계속 실행됩니다. 다시 열어 확인하십시오. 대시보드를 종료하더라도 별도 연구 프로세스는 중단 명령을 받기 전까지 계속 실행될 수 있습니다. 강제 종료 대신 안전 중단을 사용하십시오. CLI `RUN_RESEARCH.bat run` 등 기존 명령도 계속 사용할 수 있습니다. CLI로 시작한 연구는 수치만 연동되며 해당 CMD stdout은 대시보드 로그에 표시되지 않습니다.

표시 내용: 전체 1.4억 transitions 진행률, 14개 실험 진행, warm/할당/학습/평가 단계, steps/s 및 현재 속도 기반 추정 시간(평가 제외), GPU 사용률/온도/VRAM(nvidia-smi가 있을 때), reward(rollout 마지막 tick 평균)/loss/KL/종료 에피소드 성공률/유효 관측 수, 정상/장애 평가, 원본 무결성. 브라우저는 2초 간격으로 읽습니다. 학습 worker는 대략 3초 이상 간격으로 해당 rollout의 world 0 실제 물리 위치, Observer 추정 위치, 목표 경로, 짧은 실제 이동 표본, 8개 실제 관절각 및 마지막 적용 명령, 최대 128개 유효 world의 VAE 평균 PCA/투영 표준편차, world 0 temporal/scene attention을 `telemetry.json`에 기록합니다. 이는 3D 렌더링/동영상이 아니라 2D 지도와 관절 상태 표본이며 평가 중에는 마지막 훈련 표본을 보여줍니다. B/F/G는 VAE/Attention이 없어 표시하지 않습니다. PCA는 매 표본마다 기준을 다시 맞추므로 시점 간 축 이동을 그대로 해석해서는 안 됩니다. 표시 분산은 보정된 물리 상태 불확실성이 아닙니다. 표본 추출은 학습 난수를 사용하지 않으나 소량의 GPU/CPU 처리 비용이 발생할 수 있고 실제 처리량 영향은 아직 GPU에서 측정하지 않았습니다.

추가 로그: `runs/coordinator.json`, `runs/dashboard_process.log`, 각 실험 폴더의 `phase.json`, `telemetry.json`. 원본 버전의 checkpoint signature와 정확하게 일치하는 경우 기존 체크포인트를 재개하도록 호환 처리했으며 다른 구조/설정은 기존과 같이 거부합니다. 재개 시 과거 로그와 체크포인트 step이 다를 수 있으므로 dashboard 진행률은 마지막 보고 값입니다. UI는 원래 14회 실행을 유지합니다. 기존 대시보드와 본 연구가 동시에 실행되는 것은 가능하나 같은 연구를 중복 실행하거나 기존 실기체/시뮬레이터와 GPU를 공유하여 동시에 학습하는 것은 권장하지 않습니다.

대시보드 서버는 loopback 주소에만 bind하며 제어 POST는 세션 토큰을 요구합니다. 기존 학습 worker의 네트워크 차단은 그대로 유지됩니다. OS 수준 격리가 아니므로 GPU/venv 자원 공유 및 native extension 제한은 기존과 같습니다. CPU telemetry 7종, 난수 상태 보존, HTTP API/중복 실행/중단 토큰, 14개 PPO update 재검증, 브라우저 HTML fixture 렌더링을 수행했습니다. 컨테이너 브라우저 정책으로 실제 URL 브라우저 이동은 차단되어 API bridge로 HTML 렌더링을 검증했고, HTTP 자체는 Python 로컬 요청으로 확인했습니다. Windows BAT와 CUDA/MuJoCo 실제 학습은 미검증입니다. `DASHBOARD_TEST_RESULTS.txt` 참조.

## 6000-world 업데이트
- 기본 6000 병렬 world × 16 ticks = 96000 transitions/update. 104 full updates + 12000 transitions (2 ticks) + 4000 transitions (tail allocation, 1 tick) = 10000000. OOM 없을 때의 일정이며 마지막 allocation에서는 물리/관측 상태가 새로 초기화됩니다.
- 초기 또는 tail 할당 OOM이면 6000→3000→1500→750… (tail은 잔여 수부터) 순서로 시도합니다. PPO 실행 도중 OOM은 이전 체크포인트를 보존한 채 오류로 중단하며 자동 복구를 보장하지 않습니다.
- 120-trial 평가와 10-world smoke는 변경하지 않습니다.
- 이전 main 설정과 혼합하지 마십시오. 실행을 안전 중단하고 lock이 없음을 확인한 후, 기존 runs/main이 있으면 사용하지 않은 이름(예: main_1000_backup)으로 변경한 뒤 실행하십시오. 기존 결과는 삭제하지 않습니다. 새 설정을 적용하려면 dashboard도 닫고 다시 여십시오.
- 실제 CUDA 6000-world PPO는 제작 환경에서 검증하지 못했습니다. GPU 메모리/학습속도는 현장 실행 로그에서 확인하십시오.

## CUDA error 700 recovery update

Stop the research runner and close the dashboard before extracting the update at the project root. Do not delete or rename `runs/main`. Keep the existing `settings.json`, `snapshot`, initial weights and checkpoint files. Run `RUN_DASHBOARD.bat`, then press 전체 학습 / 재개. Existing 6000-world checkpoints are accepted if model, config, weight and snapshot hashes match. If A_frozen/checkpoint.pt holds 10,000,000 steps it skips PPO training and runs only missing evaluation stages. Otherwise resumes at the last durable checkpoint. A displayed 100% does not itself certify checkpoint persistence. The checkpoint does not save physics world/RNG trajectory state, so resume is not bitwise replay.

Training allocations (6000 worlds and exact final tail), clean evaluation and faults evaluation now run in separate worker processes. CUDA error 700 triggers one retry in a fresh process from the last checkpoint, then stops with a diagnostic log if repeated; no automatic reduction of the requested training worlds on illegal address. Existing allocation OOM fallback remains. Each stage logs to `runs/main/<variant>_<mode>/worker_<stage>.log`; inspect the earliest error, not repeated release_now lines. GPU results are not declared valid until synchronization and evaluation completion. Existing production files and research snapshot are unchanged. CPU-only tests cover model/PPO and mocked stage recovery; actual Windows/CUDA behavior has not been tested here.

## Stop / resume recovery hotfix (cumulative CUDA700 update)
- Close the old dashboard process before updating. Do not rename or delete `runs/main`.
- Run `RECOVER_RESEARCH.bat` from the research folder to terminate only matching absolute `run.py` Python processes and clear the stale lock after checking process exit. Uncommitted updates may be lost; existing checkpoints and evaluations are not deleted.
- Start `RUN_DASHBOARD.bat`, then click full training/resume. The dashboard also has an explicit forced recovery button.
- Cooperative stop is now monitored by the coordinator independently of worker stdout. After 45 seconds it attempts to terminate the owned worker tree. A genuinely stuck driver may still require reboot; never remove a lock while a process is alive.
- Linux CPU subprocess tests passed. Windows CIM process inspection and CUDA driver recovery are not runtime-tested here.

## 통합 병렬 평가 업데이트 (최신 실행 방식; 앞선 평가 순서 설명을 대체)

기존 대시보드에서 안전 중단하고 실행 종료/lock 해제를 확인하십시오. 대시보드 CMD도 닫은 다음 프로젝트 루트에 누적 업데이트 ZIP을 압축 해제하십시오. `runs/main`은 삭제하거나 이름을 변경하지 마십시오. `RUN_DASHBOARD.bat` → 전체 학습/재개. 기존 학습용 settings.json, engine.py, model.py, snapshot_manifest.json, snapshot 및 initial_weights는 기존 Stop/Resume Recovery 패키지와 동일합니다. 누적 ZIP은 이전 중단·재개 및 CUDA700 수정도 포함합니다. 기존 `.venv` 재설치 불필요.

- 14개 선택 실험의 학습을 먼저 완료(기존 완료 모델 및 체크포인트 재사용), 이후 정상/장애 120개씩 최대 3360개 시험을 한 GPU worker에서 평가. 기존 완료 시험을 제외한 시험 수와 6000 중 작은 값이 초기 평가 world 수. 메모리 부족 시 별도 CUDA 프로세스에서 절반 크기로 재시도. CUDA700은 이전처럼 동일 단계 한 번 재시도하고 재발 시 진단 로그를 남겨 중단합니다.
- A~G 각 모델은 자신의 슬롯에만 행동을 계산합니다. 종료 슬롯은 Actor/Observer 추론에서 제외하고, 대기 시험이 있을 때 재사용합니다. 단, 고정 크기 MuJoCo Warp 물리 world 자체는 종료될 때까지 유지됩니다. CUDA Graph는 실제 GPU 검증 전까지 사용하지 않습니다.
- 기존 65초 가상 시간, 40ms 제어주기, 1ms 물리 적분, 종료 규칙, 35mm 목표 반경, 평가 지도 및 장애 일정 유지. 신규 통합 평가에서는 각 원래 suite/trial에 고정된 물리 랜덤화, 관측 노이즈 및 PWM 지연 난수를 사용하므로 같은 시험의 신규 모델 비교 조건이 같고 풀 크기/재시작에 관계없이 동일한 난수 입력을 사용합니다. GPU 부동소수점 연산의 bitwise 일치는 보장하지 않습니다. 기존 완료 suite의 체크포인트 SHA 및 시험 메타데이터를 확인한 후 재사용하고, 결과에 `legacy_single_suite_v1`로 표시합니다. 신규 `pooled_common_random_v1`과 기존 suite는 지도/평가 기준은 같지만 실제 난수열은 다를 수 있어 엄밀한 동일 난수 비교에서는 신규 결과만 비교해야 합니다.
- 평가 종료 trial을 약 25 tick마다 GPU 동기화 후 각 실험 `clean_pool_partial.json` / `faults_pool_partial.json`에 원자적으로 저장합니다. 강제 중단/오류 시 마지막 기록 이후의 시험 및 진행 중이던 시험은 재실행합니다. 학습 checkpoint.pt에는 쓰지 않습니다. `pool_progress.json`, `pool_performance.json`(마지막 실행 구간 처리량), `POOL_eval/worker_pool.log`를 확인하십시오. `comparison.csv/json`에는 평가 프로토콜도 기록됩니다.
- 평가 초기 상태는 동일 조건의 새 시험이지, 훈련 당시 물리 상태가 아닙니다. 신규 통합 방식은 GPU에서 성능/정확도를 아직 검증하지 못했습니다. CPU 테스트는 모델 라우팅, 시나리오 구성, 기존 체크포인트 읽기, 가상 평가 결과의 저장/중단/재개를 검증했습니다. `POOL_TEST_RESULTS.txt` 참조. 대시보드 GPU 테스트는 E/joint 1개, CLI `RUN_RESEARCH.bat smoke`는 14개 축소 시험으로 다중 모델 GPU 연결을 검사할 수 있습니다. smoke는 기존 본실험과 분리됩니다. 실제 실기체, 3D 영상, 배포 모델 변환은 이 업데이트에 포함되지 않습니다.

## Research scheduler / interrupt update (2026-12-11)

Stop the old research process and dashboard before extracting this cumulative update at the existing project root. Keep `runs/main` intact. Run `RUN_DASHBOARD.bat` again. No installation or production-file changes are required.

- The new schedule panel edits each of 14 jobs independently: enabled flag, absolute cumulative transition target (1–1,000,000,000), and actual checkpoint progress. The main plan persists in `runs/main/research_plan.json`; existing `active_config.json` remains the base configuration.
- `설정 저장`: future jobs read new budgets when starting. The already running worker keeps its original budget until a safe switch/restart. `저장 후 선택 모델 학습 / 전환`: requests stop, waits for the previous research coordinator/worker to exit, then starts the selected job only. It does not automatically start another model or evaluate. Stop cancels a pending switch. Keep the dashboard server running during the switch. If switching times out, use existing recovery and retry; no new worker starts until prior research processes have exited.
- `완료 모델 평가만`: evaluates enabled jobs whose saved checkpoints meet the plan target; partial jobs are skipped. `전체 학습 / 재개`: runs enabled jobs then pooled evaluation. B/F/G Joint can be excluded with one button (same configuration as Frozen). Existing trained models/disabled jobs retain their checkpoints. Evaluation summaries retain actual training step counts; different budgets are not a controlled equal-budget comparison.
- A target is cumulative, never additional steps. Targets below durable checkpoint steps are clamped to the actual checkpoint count (not unlearning). For finishing a model now, safely stop, choose its saved step count as target, and save. Reported unsaved transitions can be lost on forced stop. The checkpoint loader verifies all original signature settings except the training step budget and explicitly recognized engine revisions. The physics, seed, model architecture, observer, and other configuration are unchanged.
- Extending an already evaluated model archives its old checkpoint and evaluation files under its own `archives/` before invalidating active evaluation caches. New evaluations bind to the new checkpoint SHA-256. Mixed target counts are supported by pooled evaluation. Earlier legacy protocol results remain labeled.
- Default 6,000 training worlds and existing pooled evaluator are retained. No simultaneous model training; stop/switch starts a separate worker process. GPU allocation fallback and CUDA700 recovery remain in place. Switching restarts the simulated world and uses the durable model and optimizer, not bitwise identical physics/RNG state.
- CPU/mock tests: `python -B scheduler_selftest.py`, `python -B dashboard_selftest.py`, `python -B pool_selftest.py`. Actual CUDA physics and Windows process behavior remain unverified in the build environment.
