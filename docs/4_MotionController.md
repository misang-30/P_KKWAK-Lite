# 4. MotionController | 경유점을 관절 목표로 바꾸기

[목차](0_System_Architecture.md) · [다음 장](5_Communication_Protocol.md)

PathPlanner가 위쪽 칸을 골라도 로봇이 오른쪽을 향하고 있다면 몸을 돌려야 한다. 보행 정책은 로봇 기준으로 본 경로와 장애물, 직전까지의 몸 상태를 읽고 이번 주기에 사용할 8개 행동을 동시에 계산한다.

## 입력을 만드는 두 경로

[controller.py](../4_MotionController/kkwak_motion/controller.py)의 `predict`에서 배치 한 개의 상태 이력은 `(1, 4, 38)`, 장면은 `(1, 8, 8)`이다. 첫 번째 1은 한 번에 처리할 로봇 수다.

[scene_tokens](../4_MotionController/kkwak_motion/latent_control.py)는 한 지점을 여덟 숫자로 요약한다. 첫 네 행은 다음 경유점 최대 네 개, 뒤 네 행은 가까운 빨간 칸 최대 네 개다. 부족한 행은 0으로 채운다.

| 열 | 경유점 | 빨간 칸 |
|---|---|---|
| 0, 1 | 몸체 기준 전방·측방 거리 / 0.10 m | 같은 기준 |
| 2, 3 | 목표 방향과 현재 yaw 차의 sin, cos | 0, 0 |
| 4 | 경유점 순번 / 3 | 0 |
| 5, 6 | 1, 0 | 0, 1 |
| 7 | 유효하면 1 | 유효하면 1 |

예를 들어 정면 14 cm에 있고 진행 방향이 같은 첫 경유점은 `[1.4, 0, 0, 1, 0, 1, 0, 1]`이다. 실시간 `camera_scene`은 경로의 인접 점 차이로 방향을 계산하고 현재 yaw와의 차이를 ±0.70 rad로 제한한다.

## 기본 D 모델의 110차원 입력

`LatentPolicy.encode`는 최근 상태의 표현, 과거 이력에서 중요한 부분을 가중해 얻은 표현, 장면에서 중요한 지점을 가중해 얻은 표현을 만든다. 각각 24차원이다. D 모델은 이 세 표현과 최신 상태 38개를 연결한다. 따라서 [모델 명세](../models/D_joint_path_255200000/pair.json)의 `input_dim`은 `24×3+38 = 110`이다.

Actor는 관절별 행동을 출력한다. Critic은 상태의 기대 가치를 추정한다. [단독 실행](../4_MotionController/main.py)은 둘 다 기록하지만 실시간 제어에서는 Actor 출력의 크기와 유한성을 검사한 후 −1~1로 제한해 사용한다.

## action.json을 실제 숫자로 읽기

```bash
python 4_MotionController/main.py
python 5_Communication/main.py --action 4_MotionController/output/action.json
```

첫 명령은 예제 입력의 추론 결과를 저장하고 파일 경로를 출력한다. 두 번째는 장치를 열지 않고 목표 각도로 변환한다. `sent=false`가 정상이다.

| 필드 | 의미 |
|---|---|
| `servo_names` | 모든 배열의 채널 순서 |
| `raw_actor` | 모델 원출력 |
| `normalized_action` | −1~1로 제한한 행동. 원출력이 범위 안이면 두 배열이 같다. |
| `relative_offset_rad` | 중립에서의 상대 오프셋을 라디안으로 표시한 값 |
| `critic_value` | 가치 추정치. 각도나 성공 확률로 해석하지 않는다. |
| `scene_tokens` | 모델이 본 경유점과 장애물 |

[명령 변환 코드](../5_Communication/kkwak_comm/core/command_contract.py)의 계산은 다음과 같다.

```text
offset_deg = normalized_action × scale_deg
relative_offset_rad = offset_deg × π / 180
target_deg = clip(round(neutral_deg + offset_deg), 10, 170)
```

**이전 실행 기록을 이용한 계산 예제** — 아래 표는 이전에 저장한 action.json을 사용한다. Lite(4)의 [현재 기본 입력](../4_MotionController/tests/sample.json)으로 실행한 결과는 [검증 기록](8_Verification.md)에 따로 제시했다.

이전 기록에서 R1의 행동은 약 0.095806이다. 중립 135°에 `0.095806 × 50° ≈ 4.79°`를 더한다. 상대량은 약 0.08361 rad이고 반올림한 목표는 **140°**다. 같은 명령이 반복돼도 매번 4.79°씩 누적되지 않는다.

| 채널 | R1 | R2 | L1 | L2 | R3 | R4 | L3 | L4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 중립(°) | 135 | 45 | 45 | 135 | 170 | 10 | 10 | 170 |
| 스케일(°) | 50 | 50 | 50 | 50 | 48 | 48 | 48 | 48 |
| 예제 행동(근사) | .09581 | .15405 | −.22160 | .20791 | .12519 | .15656 | .43534 | .00009 |
| 직접 목표(°) | 140 | 53 | 34 | 145 | 170 | 18 | 31 | 170 |

R3은 중립 170°에서 양의 오프셋을 더하므로 상한 170°에 걸린다. `step=0`은 주기별 변화량 제한을 생략한다. `step=3`이라면 이전 R1 명령이 135°일 때 이번에는 최대 138°다. 실제 세션은 장치가 지원하는 제한을 확인한다. 각도 제한만으로 조립된 다리 사이의 간섭을 판정할 수 없다.
