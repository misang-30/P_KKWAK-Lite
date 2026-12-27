# KKWAK 시스템 아키텍처

**KKWAK_Lite · 설계안 v1.2 · 2026-12-27**

CV_Game을 한 번 실행하면 카메라 영상에서 게임판과 로봇 상태를 읽고, 이동 경로를 계획한 뒤, 각 경유점을 따라갈 관절 명령을 생성해 ESP32로 전송한다. 다음 영상에서 실제 움직임을 관측해 제어를 이어간다.

이 문서는 KKWAK_Lite의 목표 폴더 구조와 모듈 간 인터페이스를 정의한다. 기존 KKWAK Studio에서 확인한 동작은 이식 기준으로 표시했다.

## 1. 전체 구조

**실행 주체는 PC의 CV_Game이다.** 사용자는 GUI에서 카메라와 로봇을 연결하고 주행을 시작하거나 정지한다. 경로 계획, 상태 추정, 보행 제어는 PC에서 실행한다. ESP32는 명령을 검증하고 각 서보를 구동한다.

```mermaid
flowchart TD
    CAM[외부 카메라] --> V
    subgraph PC["PC · CV_Game"]
        V["1_Vision GUI<br/>영상 인식과 게임 상태 관리"]
        P["2_PathPlanner<br/>격자 경로 계산"]
        O["3_Observer<br/>로봇 상태 추정"]
        C["4_Control Planner<br/>경유점 추적과 보행 제어"]
        T["5_Communication<br/>명령 전송과 응답 확인"]
        V -->|게임판과 시작 칸| P
        V -->|위치와 방향 및 촬영 시각| O
        P -->|경유점 목록| C
        O -->|추정 자세와 상태 이력| C
        V -->|장애물과 주행 승인| C
        C -->|제한을 적용한 관절 명령 8개| T
        T -->|명령 응답과 연결 상태| C
        C -->|이전 행동 이력| O
    end
    T -->|USB 또는 Wi-Fi UDP| F["6_Robot/firmware · ESP32-C3"]
    F -->|명령 응답과 오류| T
    F --> D[PCA9685 및 서보 8개]
    D -->|게임판 위 로봇 이동| CAM
```

폴더 번호는 기능 구분용이다. **PathPlanner와 Observer는 서로 다른 입력을 처리하며, 두 결과가 Control Planner에서 합쳐진다.** 경로가 그대로 유지되는 동안에도 상태 추정과 보행 제어는 계속 실행된다.

## 2. 폴더별 책임

```text
KKWAK_Lite/
├── 1_Vision GUI/
│   └── cvgame/
├── 2_PathPlanner/
├── 3_Observer/
├── 4_Control Planner/
├── 5_Communication/
│   ├── USB/
│   ├── WiFi/
│   └── Protocol/
├── 6_Robot/
│   ├── firmware/
│   ├── 3DModeling/
│   └── docs/
└── docs/
```

최상위 폴더명은 현재 프로젝트를 따른다. 하위 구성은 개발을 진행하며 채울 권장 구조다.

| 실제 폴더 | 담당 기능 | 주요 출력 |
|---|---|---|
| `1_Vision GUI/` | 프로그램 시작·종료, 영상 수집, 보정, 맵 인식, 게임 규칙, 화면 표시 | 게임 상태, 카메라 관측값, 주행 승인 |
| `2_PathPlanner/` | PPO로 이동할 칸의 순서를 계산하고 경로 유효성 검사 | 격자 경로, 물리 좌표 경유점, 실패 사유 |
| `3_Observer/` | 관측 시각과 이전 행동을 반영해 현재 자세 및 모델 상태 갱신 | 추정 자세, 상태 이력, 관측 유효성 |
| `4_Control Planner/` | 경유점 통과 판정, Actor 추론, 관절 명령 변환 및 제한 | 8채널 명령, 제어 상태 |
| `5_Communication/` | USB·Wi-Fi 연결, 명령 인코딩과 송수신, ACK 대조, 통신 장애 감지 | 명령별 전송 결과, 연결 상태, 오류 사유 |
| `6_Robot/` | 로봇 펌웨어, 기구 설계, 조립·배선·보정 자료 관리 | 실기체 구동 및 응답, 제작·정비 자료 |
| `docs/` | 설계, 좌표계, 통신 규격, 모델 출처, 시험 기록 | 재현 및 인수인계 자료 |

### 2.1 파일 구성 제안

| 폴더 | 권장 파일 | 구현 범위 |
|---|---|---|
| `1_Vision GUI` | `main.py`, `runtime.py`, `dashboard.py` | 실행 모드, 작업 시작·정지, GUI 이벤트와 상태 표시 |
| | `cvgame/`, `game_state.py`, `contracts.py` | 기존 CV_Game 보정·검출 코드, 게임 상태, 공통 데이터 형식 |
| `2_PathPlanner` | `path_planner/api.py`, `policy.py`, `grid.py` | 모델 로딩, 행동 선택, 좌표 변환 및 경로 검사 |
| `3_Observer` | `observer/api.py`, `history.py` | 관측 패킷 변환, 추정 모델, 이력 초기화 |
| `4_Control Planner` | `control_planner/api.py`, `tracker.py`, `actor.py` | 경유점 인덱스, 장면 입력 생성, 행동 추론 |
| | `safety.py`, `model_pair.py` | 관절 범위와 변화량 제한, 모델 쌍 검증 |
| `5_Communication` | `communication.py`, `Protocol/` | 공통 전송 인터페이스, 패킷 인코딩·해석, 명령과 응답 대조 |
| | `USB/`, `WiFi/` | 직렬 포트 또는 UDP 연결, 전송과 수신, 시간 초과 감지 |
| `6_Robot/firmware` | `sesame-c3-pca9685_micu/`, `레퍼런스.txt` | ESP32 소스와 외부 원본 출처, 변경 이력 관리 |
| `6_Robot/3DModeling` | `CAD/`, `STL/` | 수정 가능한 기구 설계 원본과 출력용 부품 파일 관리 |
| `6_Robot/docs` | `Assembly.md`, `Wiring.md`, `Calibration.md` | 부품 목록과 조립 순서, 핀맵과 배선도, 서보 채널별 방향·중립각·가동 범위 기록 |
| `docs` | `KKWAK_System_Architecture.md`, `Coordinates.md`, `Protocol.md`, `Test_Report.md` | 설계 기준과 시험 결과 분리 |

**Python 연결 방식** — 숫자와 공백이 있는 상위 폴더는 유지하고, 내부에 `path_planner`, `observer`, `control_planner`처럼 가져올 수 있는 패키지를 둔다. 루트의 `RUN.bat`에서 작업 위치와 모듈 검색 경로를 한 번 설정하고 `1_Vision GUI/main.py`를 실행한다. 하위 모듈은 GUI 위젯을 직접 참조하지 않는다. 공통 타입은 GUI 의존성이 없는 `contracts.py`에 둔다.

### 2.2 로봇 제작 자료와 시스템 문서의 경계

PC의 `4_Control Planner`가 관절 명령을 만들고 `5_Communication`이 전송하면 `6_Robot/firmware`가 수신해 모터를 구동한다. `3DModeling`과 로봇 전용 `docs`는 제작 및 정비용 자료이므로 PC 프로그램을 실행할 때 불러오지 않는다.

- **프로젝트 공통 문서** — 루트의 `docs/Protocol.md`에 PC와 로봇이 공유하는 명령 형식, 단위, 응답 규칙을 정의한다.
- **로봇 전용 문서** — `6_Robot/docs/Wiring.md`에 각 명령 채널이 실제 어느 다리와 관절에 연결되는지 기록한다. 통신 규격은 상대 경로 `../../docs/Protocol.md`로 연결한다.
- **기구 변경 이력** — 서보나 링크 길이를 변경하면 `6_Robot/docs/Calibration.md`에 해당 기구 버전, 펌웨어 버전, 검증한 관절 범위를 함께 기록한다.

## 3. 모듈 간 데이터 규격

아래 이름은 새 프로그램의 제안 인터페이스다. 기존 모델에 데이터를 전달할 때 순서·단위·정규화·이력 길이를 기존 로더와 맞춘다.

| 데이터 | 생성 → 사용 | 필수 정보 |
|---|---|---|
| `Observation` | Vision → Observer | 프레임 번호, 촬영 시각, 맵 버전, x·y, 방향, 검출 유효 여부 |
| `GameState` | Vision → PathPlanner·GUI | 5×5 맵, 시작 칸, 진행 방향, 수집 상태, 목표, 맵 버전 |
| `Route` | PathPlanner → Control Planner | 경로 ID, 맵 버전, 순서가 있는 칸과 경유점, 성공 여부, 실패 사유 |
| `StateEstimate` | Observer → Control Planner | 추정 시각, 자세, 상태 이력, 마지막 유효 관측의 경과 시간 |
| `Action` | Actor → 명령 변환부 | 정규화된 실수 8개, 경로 ID, 제어 주기 번호 |
| `MotorCommand` | Control Planner → Communication | 제한된 목표값 8개, 제어 주기 번호, 세션 정보 |
| `CommandPacket` | Communication → Firmware | 기존 USB 또는 UDP 규격으로 인코딩한 명령 |
| `RobotFeedback` | Firmware → Communication | 응답 식별 정보, 수신 시각, 오류 상태, 사용 가능한 보드 상태 |

**예시** — 로봇이 `(4, 2)`에서 `(3, 2)`로 이동할 때 PathPlanner는 다음 칸을 지정한다. Observer는 두 칸 사이에서 로봇이 실제로 어디에 있는지 추정한다. Control Planner는 현재 방향과 경유점까지의 차이를 반영해 매 제어 주기마다 8개 출력을 다시 계산한다. 경유점 통과 조건이 충족되면 다음 목표로 전환한다.

### 3.1 제어와 통신의 경계

`4_Control Planner`는 보행 제어기(Locomotion Controller) 역할을 한다. 경유점을 추적하고 모델 출력을 관절별 목표값으로 변환한다. `5_Communication`은 동일한 목표값을 선택한 전송 방식에 맞게 인코딩한다. 채널 순서, 반전, 각도 보정은 두 모듈을 합쳐 한 번만 적용한다.

| 상황 | 5_Communication | 4_Control Planner 및 CV_Game |
|---|---|---|
| 정상 응답 | 현재 세션의 명령과 ACK를 대조해 결과를 반환한다. | 기존 제어기의 갱신 규칙에 따라 행동 이력을 기록한다. 경유점 도달은 관측과 추정 자세로 판단한다. |
| 지연·중복 응답 | 이전 세션의 응답과 이미 처리한 응답을 구분한다. | 같은 제어 주기의 상태를 두 번 갱신하지 않는다. |
| 연결 두절 | 전송 대기 중인 보행 명령을 폐기하고 장애를 알린다. | 주행 승인을 해제하고 Fault로 전환한다. 연결이 복구되어도 사용자 재승인 전에는 보행하지 않는다. |

ACK의 의미는 펌웨어가 정의한 응답 범위로 한정한다. 실제 로봇이 목표 위치에 도달했는지는 다음 카메라 관측으로 확인한다.

### 3.2 좌표계와 시간

- 격자 주소는 `(row, col)` 순서이며 좌상단이 `(0, 0)`이다. 기존 5×5 맵의 중앙 칸 `(2, 2)`가 물리 좌표의 원점이다.
- 기존 `kkwak_core/map_routes.py`의 칸 중심은 `x = (col - 2) × pitch`, `y = (2 - row) × pitch`이다. 기본 칸 간격은 0.14 m다. 위 예시의 두 칸은 각각 `(0, -0.28) m`, `(0, -0.14) m`다.
- 화면의 우측과 위쪽을 각각 물리 좌표의 +x, +y로 둔다. GUI에서 위쪽을 0°로 표시할 경우 모델 입력의 영점·회전 방향과 대조한다. 상하좌우 네 자세를 기존 코드와 비교하고 변환은 한곳에서만 수행한다.
- PC 내부 시각은 단조 증가 시계의 초 단위로 통일한다. 촬영 시각과 처리 완료 시각을 구분한다. 보드의 자체 시각은 동기화 없이 PC 시각과 직접 빼지 않는다.

## 4. 실행 흐름과 주기

| 작업 | 실행 조건 | 지켜야 할 동작 |
|---|---|---|
| 영상 처리 | 새 프레임 수신 | 최신 관측값을 발행하고 오래된 프레임의 누적을 방지한다. |
| 경로 생성 | 맵 확정, 목표·게임 규칙 변화, 기존 경로 무효화 | 같은 맵에서 유효한 경로를 재사용한다. 늦게 도착한 과거 맵의 결과는 폐기한다. |
| 상태 추정 및 제어 | 기존 모델 기준 40 ms, 25 Hz | 추정과 행동 생성을 순서대로 수행한다. 지연 시 누락된 명령을 몰아서 전송하지 않는다. |
| 통신 | 전송 가능 상태 및 응답 수신 | 기존 USB·UDP별 응답 처리와 복구 조건을 보존한다. |
| GUI 표시 | 화면 갱신 시 | 최신 상태의 복사본을 읽는다. 영상 표시나 파일 저장이 제어 루프를 막지 않도록 한다. |

### 한 제어 주기에서 수행할 일

1. 같은 맵 버전의 최신 관측값과 유효 경로를 읽고 주행 승인, 관측 경과 시간, 통신 상태를 검사한다.
2. 기존 제어기가 사용하는 이전 행동과 관측 패킷으로 `estimate(now_s, prev_action, packet)`를 호출한다.
3. 추정 자세와 실제 관측값을 바탕으로 경유점 통과 여부를 판정한다. 목적지 도달 시 완료 상태로 전환한다.
4. `policy(pose, route, index, red)`에 필요한 장면 정보와 Observer 이력을 조립한다. 기존 Actor 출력은 범위가 `[-1, 1]`인 값 8개다.
5. 출력 개수와 유한성을 검사한다. 모델 출력을 기존 변환식으로 관절 명령에 매핑한 뒤 채널 순서, 반전, 보정값, 가동 범위와 변화량 제한을 적용한다.
6. Shadow에서는 명령을 기록하고, Running에서는 통신 모듈을 통해 승인된 장치로 전송한다. 기존 응답 대기 구간에서는 일치하는 ACK를 받기 전에 내부 상태나 경유점을 중복 갱신하지 않는다.

**중요한 구현 경계** — 기존 `ObserverController.policy()`는 `self.states` 이력을 사용한다. 첫 이식에서는 같은 제어기 인스턴스를 공유하고 두 모듈이 각각 `estimate()`와 `policy()`를 호출한다. 추정 위치 세 값만 넘기면 기존 Actor 입력을 재현할 수 없다. 출력 비교를 통과한 후에 이력을 명시적인 데이터로 분리한다.

## 5. 실행 모드와 예외 처리

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Preview: 카메라 연결
    Preview --> Shadow: 맵과 모델 확인
    Shadow --> Ready: 통신 및 출력 검사 통과
    Ready --> Running: 사용자 주행 승인
    Running --> Stopped: 목표 도달 또는 정지 요청
    Running --> Fault: 관측 또는 통신 오류
    Fault --> Preview: 원인 해소 및 초기화
    Stopped --> Preview: 새 게임
```

- **Preview** — 화면에서 보정 결과, 칸 번호, 로봇 방향, 맵 유효성을 확인한다.
- **Shadow** — 실제 관측값으로 경로와 관절 명령까지 계산한다. 구동 명령 전송은 통신 계층에서 차단한다.
- **Running** — 사용자가 주행을 승인한 세션에서만 모터 명령을 보낸다. GUI에 목표 칸, 관측 경과 시간, 제어 주기, 마지막 응답과 정지 사유를 표시한다.
- **Fault** — 맵 무효화, 관측 시간 초과, 잘못된 출력, 응답 불일치 시 새 보행 명령을 차단하고 기존 장치별 정지 절차를 수행한다. 복구 시 과거 명령과 이력을 폐기하고 재승인을 받는다.

PC의 정지 요청과 보드의 실제 정지 여부를 구분한다. PC 연결이 끊겼을 때의 보드 동작, 정지 명령 형식, 허용 시간은 현재 펌웨어와 대조해 `Protocol.md`에 기록한다. 기존 Studio의 펌웨어와 현재 보관된 외부 펌웨어의 호환성은 검증 전까지 미확정이다.

## 6. 기존 Studio에서 이식할 항목

| 대상 | 기존 소스 또는 자산 | 보존할 조건 |
|---|---|---|
| Vision GUI | `app/cvgame/`, `app/real_observer/camera_channel.py` | 보정값, 좌표계, 촬영 시각, 맵 잠금 |
| PathPlanner | `kkwak_core/map_routes.py`, `kkwak_core/policy/led_rl/policy_unlocked.py`, `app/real_observer/drive.py` | 시작 방향, 금지 칸, 경로 검사와 우회 처리 |
| Observer | `kkwak_core/camera_observer.py`, `app/real_observer/pose_filter.py` | 이전 행동, 이력 초기화, 관측 지연 처리 |
| Control Planner | `kkwak_core/latent_control.py`, `app/real_observer/drive.py`, `spatial_guard.py`, `recovery.py` | 모델 입력, 경유점 판정, 명령 제한과 복구 |
| PC 통신 | `app/real_observer/` 아래 `transport.py`, `wifi_transport.py`, `async_wifi.py` | 명령 인코딩, ACK 대응, 연결 상태 관리 |
| Robot 펌웨어 | `6_Robot/firmware/sesame-c3-pca9685_micu/`와 Studio의 `firmware/src/` 비교 | 명령 규격, 핀 배치, 채널 대응, 정지 동작 |

### 모델 관리

- 경로 계획은 기존 `app/models/ppo_policy_v6_universal_unlocked.npz`로 먼저 검증한다. LED 학습용 ZIP의 별도 정책으로 임의 교체하지 않는다.
- 보행 모델은 기존 `config/runtime.json`의 `joint_pair`가 가리키는 `D_joint_path_255200000`을 이식 기준으로 둔다. `actor.pt`, `observer.pt`, `pair.json`을 하나의 디렉터리에 보관하고 시작 시 두 파일의 해시를 검사한다.
- 기존 메타데이터의 `hardware_validated` 값은 `false`다. 파일 일치 여부와 실제 로봇 검증 결과는 별도로 기록한다. 초기 통합 범위에서 재학습은 제외한다.
- 로봇 주소와 인증키는 로컬 설정으로 관리한다. 공개 저장소에는 값이 비어 있는 설정 예시만 둔다.

## 7. 개발 순서와 완료 기준

전체 흐름은 위에서부터 설계하고, 실제 코드는 각 모듈이 기존 결과를 재현하는지 확인하면서 연결한다.

| 단계 | 개발 작업 | 통과 기준 |
|---|---|---|
| 01 | 기존 주행 기록에서 테스트 입력과 기준 출력을 보존한다. | 동일한 맵, 시각, 초기 자세, 이전 행동, 모델을 다시 불러올 수 있다. |
| 02 | CV_Game에서 가상 관측값과 모의 통신으로 전체 흐름을 연결한다. | 하드웨어 없이 시작, 경로 생성, 정지, 오류 전환이 가능하다. |
| 03 | Vision을 연결하고 맵과 로봇 자세를 그린다. | 중앙·모서리 좌표와 네 방향이 일치하고 맵 재설정 시 이전 경로가 사라진다. |
| 04 | PPO 경로 계획을 연결한다. | 동일 조건에서 기존 경로와 비교하고, 금지 칸이나 유효하지 않은 목표를 검출한다. |
| 05 | Observer와 Actor를 Shadow 모드로 연결한다. | 기존 기록과 프레임별 추정값, 경유점 인덱스, 8개 출력, 제한 후 명령을 비교한다. 구동 명령 전송은 0건이다. |
| 06 | 지연, 카메라 유실, 잘못된 ACK, 중복 응답을 모의 입력한다. | 오류 시 새 보행 명령이 차단되고 복구 후 승인 없이 출발하지 않는다. |
| 07 | 펌웨어의 명령 규격과 채널 대응을 확인한 뒤 실기체 검증을 분리해 진행한다. | 시험한 로봇 구성, 주기 분포, 주행 성공·실패, 정지 결과를 기록한다. |

**첫 번째 개발 목표** — `1_Vision GUI`에서 게임판과 로봇을 인식한 후 `2_PathPlanner`가 반환한 경로를 영상 위에 겹쳐 표시한다. 이때 좌표 변환과 경로 갱신을 먼저 검증하면 이후 보행 실패의 원인을 인식·계획·제어 단계로 나누어 추적할 수 있다.
