# 7. Runtime | 실행 모드와 한 주기의 동작

[목차](0_System_Architecture.md) · [검증으로 이동](8_Verification.md)

각 모듈의 `main.py`를 따로 실행하면 예제 입력으로 결과 파일 하나를 얻는다. 실제 카메라는 계속 갱신되므로 누군가는 이전 명령과 이력을 기억하고 다음 실행 시점, 재계획, 정지를 관리해야 한다. 그 역할을 [runtime](../runtime/README.md)이 맡는다. `__init__.py`는 패키지를 구성하는 파일이고 실행 흐름은 [루트 진입점](../main.py)에서 시작한다.

## 모드 선택

| 루트 명령 | 입력과 동작 | 실물 명령 |
|---|---|---|
| `python main.py --demo` | 합성 영상으로 GUI 확인 | 없음 |
| `python main.py --simulate` | 예제 맵으로 모듈별 JSON 입출력을 한 번 연결 | 없음 |
| `python main.py --test` | 합성 카메라 입력으로 여러 제어 주기 실행 | USB와 소켓 접근을 차단 |
| `python main.py` | 실제 카메라 대시보드와 제어 탭 | 시작만으로는 없음 |
| `python main.py --shadow --seconds 10` | GUI가 갱신 중인 실제 관측으로 추론 | 없음 |
| `python main.py --check-link --robot-id ABCD` | 저장된 통신 설정으로 장치 확인 | 조회 |
| `--live` | 실물 제어 세션 | 승인 후 구동 가능 |

**Shadow를 쓸 때**는 카메라 GUI를 유지한다. 보드를 읽고 맵을 잠근 뒤 GUI에서 Shadow(기본 20초)를 시작하거나 다른 터미널에서 위 Shadow 명령을 실행한다. 둘을 동시에 시작하지 않는다. 계산한 목표를 다음 주기의 이전 명령으로 사용하지만 마커는 화면에서 저절로 움직이지 않는다. 움직임을 물리적으로 모사하는 모드가 아니기 때문이다.

## GUI에서 시작하면

[루트 진입점](../main.py)이 `0_GUI/main.py`에 `--observer-export`를 전달한다. [제어 탭](../0_GUI/runtime_panel.py)은 모드에 맞춰 별도 Python 프로세스를 `--managed`로 시작한다. GUI는 약 60 ms마다 자식 프로세스의 출력을 확인한다. 이는 제어 루프의 목표 간격 40 ms와 별개다.

1. [drive.py](../runtime/drive.py)가 실행 옵션과 모델을 확인한다. 실물 모드는 대상 장치, 단일 실행 여부, 사용자 승인도 검사한다.
2. [safety.py](../runtime/safety.py)와 [camera_packet.py](../runtime/camera_packet.py)가 관측 시각, 맵, 보드 변환, 로봇 검출 여부를 확인한다.
3. [planner.py](../runtime/planner.py)가 경로 모듈을 불러온다. RouteTracker가 현재 경유점과 경로 진행을 관리한다. 같은 경로를 매 주기 처음부터 계산하지 않는다.
4. [pipeline.py](../runtime/pipeline.py)가 Observer와 MotionController를 연결한다. 모델은 반복문 밖에서 준비하고 입력 이력은 주기마다 갱신한다.
5. [control_loop.py](../runtime/control_loop.py)가 행동을 각도로 바꾼다. [deadlines.py](../runtime/deadlines.py)는 프레임 시각과 세션 종료 시점 등을 고려해 명령을 보낼 수 있는 기한을 계산한다. 늦어진 주기를 따라잡기 위해 명령을 몰아서 보내지 않는다.
6. 실물 경로에서는 응답을 확인한 목표를 이전 명령에 반영한다. Shadow에서는 계산한 후보를 사용한다. 다음 프레임에서 경유점 통과와 정체 여부를 다시 확인한다.

## 중단과 복구

[operator_input.py](../runtime/operator_input.py)는 GUI의 중단 요청과 입력 스트림 종료를 처리한다. 세션 종료 시 `finally`에서 장치 정지를 시도한다. 다른 터미널에서 시작한 세션은 해당 터미널에서 관리해야 한다. 정지 요청과 장치의 정지 확인을 구분한다.

관측이 끊기면 같은 파일을 반복해서 읽어도 촬영 시각은 앞으로 가지 않는다. [기본 설정](../config/runtime.json)의 관측 한도는 180 ms다. 카메라 복구와 통신 복구에는 별도 조건이 있다. GUI 실물 모드의 5초는 제어 시간 예산이다. 승인 직후 기립 준비가 시작될 수 있고 준비 및 정지 시간도 별도로 든다.

## JSONL 로그 읽기

일반 세션은 `runtime/logs`에 한 줄마다 JSON 객체를 쓴다. 시작 단계에서 종료됐다면 `.startup.jsonl`도 확인한다. `--test`는 임시 폴더를 사용한다.

| `kind=tick`의 필드 | 해석 |
|---|---|
| `period_ms` | 앞선 제어 주기와의 실제 간격. 목표 40 ms는 25 Hz에 해당한다. |
| `camera_age_s` | 촬영 이후 경과한 초. 0.12는 120 ms다. |
| `observer_ms`, `policy_ms` | 상태 추정과 행동 추론에 걸린 밀리초 |
| `waypoint`, `estimate_pose` | 현재 목표 칸과 추정한 실제 공간 자세 |
| `estimated_state_38`, `estimated_foot_contacts` | 몸 상태와 접촉 추정값 |
| `previous_servo`, `requested_deg` | 이전 명령과 새 목표 각도 |
| `ack_s`, `command_ms` | 응답 시각과 명령 처리 소요 시간. Shadow에서는 응답이 없다. |

아래 코드를 프로젝트 루트에서 Python으로 실행하면 마지막 Shadow 로그를 요약할 수 있다. 파일이 없으면 카메라 Shadow 세션을 먼저 완료한다.

```python
import json
from pathlib import Path
from statistics import median

logs = list(Path("runtime/logs").glob("*_shadow.jsonl"))
if not logs:
    raise SystemExit("저장된 Shadow 로그가 없습니다.")
path = max(logs, key=lambda p: p.stat().st_mtime)
rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
ticks = [r for r in rows if r.get("kind") == "tick"]
periods = [r["period_ms"] for r in ticks if (r.get("period_ms") or 0) > 0]
print(path.name, len(ticks), "ticks")
if periods:
    print("주기 중앙값 / 최대값(ms)", median(periods), max(periods))
if ticks:
    print("최대 관측 나이(ms)", max(r["camera_age_s"] for r in ticks) * 1000)
    print("마지막 목표", ticks[-1]["waypoint"], ticks[-1]["requested_deg"])
```

주기가 길어지면 추론 시간과 명령 처리 시간을 나눠 본다. 주기는 일정해도 관측 나이만 증가한다면 카메라 취득과 파일 갱신부터 점검한다.
