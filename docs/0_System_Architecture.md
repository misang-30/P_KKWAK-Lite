# KKWAK Lite 기술 문서 | 0. 시스템 구조

외부 카메라로 5×5 LED 보드와 로봇을 보고, 파란 칸을 수집하며 빨간 칸을 피해 초록 목표로 이동하는 시스템이다. **어느 칸으로 갈지**와 **그쪽으로 다리를 어떻게 움직일지**를 서로 다른 모델이 결정한다. 이 문서는 Lite(4)의 기본 모델과 루트 [main.py](../main.py)를 기준으로 한다.

## 먼저 따라가 볼 한 장면

아래쪽 가운데 칸에 있는 로봇이 위를 보고 있다고 하자. 바로 위가 파란 칸이고 경로 정책이 그 칸을 골랐다.

1. Vision이 시작 칸 `(4, 2)`와 연속 위치 `(2.5, 4.5)`를 구한다. 행과 열은 0부터 센다.
2. 기본 칸 간격에서 시작 위치는 `(0, −0.28) m`이고 다음 칸 중심은 `(0, −0.14) m`다.
3. Observer가 최근 관측과 직전 명령을 이용해 현재 자세와 관절 상태를 추정한다.
4. MotionController가 앞으로 14 cm 떨어진 경유점과 추정 상태를 보고 8개 관절의 이번 목표를 계산한다.
5. Shadow에서는 목표를 기록한다. 실물 모드에서는 통신 계층이 장치로 명령을 보내고 응답을 확인한다. 다음 관측으로 실제 위치가 바뀌었는지 판단한다.

위 예시는 좌표와 역할을 설명하기 위해 구성했다. 한 번의 명령으로 14 cm를 움직인다는 뜻은 아니다.

## 실행 중 데이터 흐름

```mermaid
flowchart TD
  G["GUI · 카메라와 실행 모드"] --> V["Vision · 보드와 마커"]
  V --> F["observer_state.json"]
  F --> C{"Runtime · 관측 유효성"}
  C -->|유효| P["PathPlanner · 경유점"]
  C -->|유효| O["Observer · 자세와 상태"]
  C -->|누락 또는 지연| S["복구 조건 검사 또는 정지"]
  P --> M["MotionController · 행동 8개"]
  O --> M
  M --> L["각도 변환과 제한"]
  L -->|Shadow| T["가상 목표 기록"]
  L -->|Live| U["USB 또는 Wi-Fi"]
  U --> R["ESP32와 PCA9685"]
  U -->|확인된 명령| O
  T -->|이전 목표| O
  R -->|카메라로 다시 관측| V
```

경로는 계획 시점에 여러 칸을 미리 계산한다. 제어 루프는 그 경로를 보관하고 매 주기 현재 경유점과 자세를 갱신한다. Observer와 PathPlanner는 서로 다른 질문에 답하며 MotionController에서 두 결과가 합쳐진다.

## 읽는 순서

| 문서 | 이 문서에서 확인할 질문 | 핵심 데이터 |
|---|---|---|
| [1. Vision](1_Vision_Pipeline.md) | 화면 속 마커가 어떻게 미터 좌표로 바뀌나? | 5×5 맵과 평면 자세 |
| [2. PathPlanner](2_PathPlanner_PPO.md) | PPO 학습 경험은 누가 만들고 BFS는 언제 쓰나? | 136개 입력 → 5개 점수 |
| [3. Observer](3_Observer_GRU.md) | 카메라에 안 보이는 관절은 어떻게 추정하나? | 12×15 이력 → 상태 38개 |
| [4. MotionController](4_MotionController.md) | 모델 출력이 어떻게 서보 목표가 되나? | 4×38 이력과 8×8 장면 → 행동 8개 |
| [5. 통신](5_Communication_Protocol.md) | 로봇 ID와 Wi-Fi 키는 무엇이 다른가? | 장치 확인, 명령, 응답 |
| [6. 하드웨어](6_Robot_Hardware.md) | 각도 명령은 어디에서 PWM으로 변환되나? | 논리 각도 → 펄스 폭 |
| [7. Runtime](7_Runtime_Flow.md) | GUI가 어떤 코드를 시작하고 중단하나? | 제어 주기와 로그 |
| [8. 검증](8_Verification.md) | 현재까지 무엇을 확인했나? | 재현 명령과 판정 기준 |

## 실행과 학습의 경계

- 경로 정책은 [배포 NPZ](../2_PathPlanner/models/ppo_policy_v6_universal_unlocked.npz)를 읽는다. 교육용 학습기는 별도 폴더에 새 가중치를 만든다.
- 보행 정책과 Observer는 [모델 명세](../models/D_joint_path_255200000/pair.json)에 묶인 `actor.pt`와 `observer.pt`를 쓴다. `255200000`은 명세의 학습 스텝 수다. [model_pair.py](../runtime/model_pair.py)에서 파일 조합을 확인한다.
- [기본 설정](../config/runtime.json)은 칸 간격, 관측 허용 시간, 모델 경로를 정한다. 일반 실행은 저장된 가중치로 추론한다. 카메라를 오래 켜 두어도 가중치가 갱신되지 않는다.

처음에는 [설치 안내](../README.md)를 따라 `python main.py --test`를 실행하고 [검증 범위](8_Verification.md)를 확인하면 된다. 모델 명세의 `hardware_validated`는 `false`다.
