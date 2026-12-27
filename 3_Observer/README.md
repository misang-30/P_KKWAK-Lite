# 3_Observer — KKWAK 상태 추정 모듈

## 목적
PathPlanner의 격자 경로 생성과 별개로, 지연되거나 누락된 카메라 위치 관측 및 실제 적용된 8개 서보 명령의 이력을 이용해 MotionController가 요구하는 38차원 상태와 현재 위치를 추정한다. 카메라 영상 자체를 처리하거나 경로를 계획하지 않는다. 서보 명령도 직접 전송하지 않는다.

```mermaid
flowchart LR
 V[1_Vision: 위치 및 방향] --> O[3_Observer]
 E[5_Embedded: 적용 명령 이력] --> O
 O --> M[4_MotionController]
 P[2_PathPlanner: 목표 경로] --> M
```

## 설치 및 실행 (Windows PowerShell)
`3_Observer` 폴더에서 실행한다.

```powershell
conda create -n kkwak_observer python=3.11 -y
conda activate kkwak_observer
pip install -r requirements.txt
python main.py
python -m unittest discover -s tests -v
```
기본 입력은 `tests/sample.json`, 출력은 `output/estimate.json`이다. `python main.py --input tests/sample.json --output output/result.json`으로 변경 가능하다. 예제는 합성 관측이며 실제 정확도 검증 자료가 아니다.

## 입력과 출력
입력 JSON은 시간순 레코드 배열이다. `now_s`는 단조 증가하는 제어 시간(초), `previous_action`은 실제 적용된 정규화 서보 명령 8개(-1~1), `packet`은 새 관측이 없으면 null, 있으면 `capture_s`, `x_m`, `y_m`, `yaw_rad`를 포함한다. 시간은 동일한 단조 시간 기준을 사용해야 한다. 좌표는 m, 각도는 rad이며 Vision의 픽셀/각도 좌표와 변환이 필요하다.

출력은 `valid`, `now_s`, 유효한 경우 `pose`(x,y,yaw), `state`(38개), `age_s`이다. 관측이 없거나 마지막 관측이 0.24초보다 오래되면 추정 결과를 반환하지 않는다. 호출자는 이를 안전하게 처리해야 한다.

## 모델 구조
CameraHistory는 최근 12개 제어 시점의 15차원 특징을 구성한다. 0~1 상대 XY(0.1m 단위), 2~3 상대 yaw의 sin/cos, 4 관측 나이/0.2초(최대 3), 5 새 관측 여부, 6 제어 간격/0.04초(최대 4), 7~14 적용 명령이다. 최근 최대 4개 카메라 관측으로 외삽 벡터 3개를 계산한다. GRU는 15→64(SiLU)→GRU(width=64, 제공 모델)로 처리하고 마지막 은닉 상태와 외삽을 결합하여 96차원 특징을 만든다. 상태 head 30개 및 위치 head 3개를 통해 상태와 위치를 구성한다. Hybrid 모델은 명령 이력에서 계산한 물리적 관절 prior와 학습 residual을 결합한다. 이는 실제 엔코더 측정이 아니다.

상태 벡터는 0~7 관절 위치 추정, 8~15 관절 속도 추정, 16~24 추가 동역학 상태, 25~32 실제 이전 명령 복사, 33~36 접촉 확률, 37 추가 상태값이다. 세부 동역학 의미는 원본 plant의 상태 계약과 함께 확인해야 한다.

## 파일 구성
| 파일 | 역할 |
|---|---|
| main.py | 독립 실행 및 JSON 입출력 |
| core/camera_observer.py | 관측 이력, GRU, 추정 인터페이스 |
| core/hybrid_observer.py | 물리 prior 및 residual |
| core/mg90s_v6.py, .json | 원본 MG90S 물리 근사 및 설정 |
| core/command_contract.py | 서보 명령 규약 |
| core/state_contract.py | 원본 latent_control에서 공통 상수 및 좌표 함수 추출 |
| models/observer.pt | 원본 Hybrid Observer 가중치 |
| models/actor.pt | 원본 대응 Actor; 해시 검증용, 독립 추정에서는 실행하지 않음 |
| tests/ | 합성 입력 및 단위 테스트 |
| reference/training_snapshot/ | 원본 학습 및 시뮬레이션 의존 코드 보존 |

## 통합 방법
```python
from core.camera_observer import load_observer, ObserverController, PosePacket
model = load_observer('models/observer.pt', 'models/actor.pt')
observer = ObserverController(model, None)
result = observer.estimate(1.0, [0.0]*8, PosePacket(0.99, 0.1, 0.2, 0.0))
```
인스턴스를 제어 루프에서 재사용해야 이력이 유지된다. 기존 `policy()` 메서드는 원본 호환을 위해 남겼지만 독립 모듈에서는 호출하지 않는다. 실제 Actor 실행은 MotionController 책임이다. 기존 모델은 대응 Actor 파일 SHA256을 검사하므로 임의 교체하면 로딩이 거부된다.

## 학습 및 원본 보존
원본 `train_observer_offline.py`, `train_real_observer.py`, `gpu_observer_sampling.py` 등은 reference/training_snapshot/sim/maps_p1_mujoco에 있다. 원본 학습은 물리 시뮬레이션/Actor와 결합되어 있으므로 독립 추론 모듈과 분리했다. 원본 학습 재현, GPU, 실물 연동은 검증하지 않았으며 reference는 독립 실행을 보장하지 않는다. 두 입력 ZIP의 공통 파일 128개는 바이트 단위로 동일했다. 더 큰 ZIP의 snapshot을 기준으로 보존했다. 모델 가중치와 핵심 추정 수식은 변경하지 않았으며 import 분리 및 JSON 실행 인터페이스만 추가했다.

## 검증 범위
CPU에서 원본 가중치 로딩, 38차원 추정, 관측 만료, 시간 순서 검사, 좌표 변환, Actor 해시 불일치 거부를 확인했다. 실제 로봇 정확도, Windows, CUDA 및 재학습은 미검증이다. MG90S 모델은 원본의 공학적 근사이며 실제 장착 서보에 대한 검증값이 아니다.
