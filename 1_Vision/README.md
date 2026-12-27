# 1_Vision · 게임판과 로봇 인식

BGR 영상에서 게임판 행렬, 로봇 중심 좌표와 방향을 추출한다. 카메라 없이 합성 영상으로 시험할 수 있고, [0_GUI](../0_GUI/README.md)를 실행하지 않아도 동작한다. 기본 인식 루프에서는 게임 점수나 파란 칸 수집 여부를 판정하지 않는다.

## 1. 환경과 실행

모든 예시는 `0_GUI/`와 `1_Vision/`이 보이는 프로젝트 루트에서 실행한다. 기존 `kkwak` 환경이 있다면 그대로 사용한다. 압축본에서 두 폴더를 꺼낼 때는 원본과 분리하여 기존 파일이 섞이지 않도록 한다.

```bash
conda activate kkwak
python 0_GUI/main.py --demo
```

새 환경이 필요한 경우에만 아래를 먼저 실행한다.

```bash
conda create -n kkwak python=3.12 -y
conda activate kkwak
python -m pip install -r 1_Vision/requirements.txt
```

기본 대시보드는 위 명령으로 실행한다. 웹캠은 `python 0_GUI/main.py` 실행 후 **카메라 연결**을 누른다. 아래 명령은 GUI 없이 Vision만 실행할 때 사용한다.

| 입력 | 명령 |
|---|---|
| 합성 맵과 로봇 1회 처리 | `python 1_Vision/main.py --demo` |
| 카메라 0번 | `python 1_Vision/main.py --camera 0` |
| 렌즈 및 높이 보정 없이 카메라 확인 | `python 1_Vision/main.py --camera 0 --raw` |
| 저장 영상 재생 | `python 1_Vision/main.py --video "test.mp4" --raw` |
| 저장한 맵을 고정해 시작 | `python 1_Vision/main.py --camera 0 --map 1_Vision/output/exam.json` |
| 인식 결과만 기록 | `python 1_Vision/main.py --camera 0 --no-preview` |

Vision 단독 실행 중 간이 화면이 필요하면 두 번째 터미널에서 같은 환경을 활성화하고 `python 0_GUI/monitor.py`를 실행한다. 카메라 종료는 Vision 터미널에서 Ctrl+C로 한다. 같은 출력 디렉터리에는 한 번에 한 프로세스만 기록한다.

## 대시보드와 공유하는 설정 및 결과

[대시보드 사용법](../0_GUI/README.md)에서 자동·수동 전환과 사용자 조작 순서를 확인한다. 기본 GUI는 config.json에서 통신 선택과 보정값을 복원한다. 고정 마커의 ID는 기존 Vision 설정을 사용한다. 통신 설정은 아직 제어기와 연결되지 않는다.

- `output/map.json`은 맵 읽기로 확정한 2차원 행렬이다. 맵 초기화는 이 파일과 점수를 지운다.
- `output/calibration/`에 렌즈 보정 파일과 촬영 자료를 저장한다. 기존 웹캠 보정 파일은 렌즈 보정 적용에서 선택할 수 있다.
- `output/debug/`에 개발자 탭의 결과를 저장한다. 대시보드 옵션 `--auto-export`와 `--observer-export`는 각각 카메라 상태와 관측 JSON을 output에 쓴다.
- 수동 모드에서는 네 꼭짓점을 확정하기 전까지 자동 마커 경계를 사용하지 않는다. 마커 대각선 교점에 높이 보정을 적용한 후 X와 Y 오프셋(cm)을 각각 칸 가로와 세로(cm)로 나누어 더한다. 이때 로봇 방향은 사용하지 않는다. 그 다음 맵 내부 여부와 행, 열을 계산한다.
- 아래의 live 경로와 별도 모니터는 Vision 단독 실행에만 해당한다.

## 2. 처리 흐름

```mermaid
flowchart TD
    A[카메라 또는 영상] --> B[렌즈 보정 및 ArUco 검출]
    B --> C[게임판 좌표 변환]
    C --> D[HSV 칸 분류 및 이력 투표]
    C --> E[로봇 중심과 방향 추출]
    E -->|로봇이 가린 칸 제외| D
    D --> F[관측 데이터]
    E --> F
    F --> G[state.json]
    F --> H[monitor.json 및 미리보기]
```

1. 보드 마커 0–3으로 게임판 위치를 찾고 원근 변환을 안정화한다. 기본 설정의 초기 안정화 구간은 12프레임이다.
2. 로봇 마커 10의 자세를 추출한다. 로봇이 가린 칸에는 새 색상 표본을 넣지 않는다.
3. 좌표 변환이 유효하고 미분류 칸이 없는 동일한 맵이 기본 3프레임 연속 관측되면 색상 행렬을 잠근다. 맵을 잠근 뒤에도 로봇 추적은 계속된다.
4. 자동 잠금 조건은 `--lock-frames N`으로 조정한다. 0이면 자동 잠금을 사용하지 않는다. `--map`은 지정한 지도를 즉시 잠그지만 좌표 변환이 유효해질 때까지 `map_valid`는 거짓이다.
5. 입력 해상도가 달라지면 인식 이력을 초기화한다. 보드 이동으로 좌표계가 무효화되거나 읽기 오류가 발생하면 오류 상태를 기록하고 종료한다. 배치를 확인한 후 재시작한다.

**처음에는 로봇을 제외한 게임판 전체를 보여 주는 편이 좋다.** 로봇 밑의 색상을 한 번도 보지 못하면 미분류 값이 남을 수 있다. 이미 확정된 맵이 있으면 `--map`을 사용한다.

## 3. 내부 파일

| 경로 | 역할 |
|---|---|
| [capture.py](capture.py) | 대시보드와 단독 실행에서 공용으로 쓰는 웹캠 및 영상 열기 |
| [results.py](results.py) | 대시보드 분석 결과 저장 |
| [main.py](main.py) | 입력 선택, 프레임 취득 시각, 파일 발행, 종료 처리 |
| [vision.py](vision.py) | `Vision.process()`, 맵 잠금과 유효성, 프레임과 세션 관리 |
| [vision_core.py](vision_core.py) | 기존 `Dashboard/main.py`에서 분리한 설정, `MapReader`, `locate_robot_multi`, `read_one_frame`, 합성 영상과 진단용 오버레이 함수 |
| [Mapper/aruco_detector.py](Mapper/aruco_detector.py) | 마커 검출 및 추적 품질 계산 |
| [Mapper/homography.py](Mapper/homography.py) · [stable_geometry.py](Mapper/stable_geometry.py) | 보드 변환행렬 계산, 가림 시 이전 기하 정보 검증 |
| [Mapper/robot_pose_geometry.py](Mapper/robot_pose_geometry.py) · [board_setup.py](Mapper/board_setup.py) | 마커 중심과 방향 계산, 꼭짓점 순서와 위치 검증 |
| [Calibration/](Calibration/) | 렌즈 왜곡 보정과 마커 높이 보정, 기존 장비 설정 |
| [config_5x5.json](config_5x5.json) | 기본 5×5 판, 마커 ID, 칸 크기, 색 분류 기준과 보정 옵션 |
| [performance.py](performance.py) | OpenCV 스레드 및 처리 주기 관련 설정 |
| [markers/](markers/) | 인쇄용 마커와 시트 |
| [output/](output/) | 예제 맵 `exam.json`, `expert.json`과 실행 중 생성되는 `live/` |
| [tests/](tests/) | 인식, 맵 고정, 마커 가림, 상태 무효화와 성능 관련 회귀 테스트 |

## 4. 다른 모듈에서 사용할 데이터

`1_Vision/output/live/state.json`은 처리된 최신 관측 한 건이다. 이력 파일이 아니며, 프레임마다 임시 파일을 쓴 뒤 교체한다. `monitor.json`은 최대 약 10 Hz로 동일 시점의 관측값과 미리보기 JPEG를 담는다. `--out`으로 폴더를 바꾸면 monitor.py에도 같은 경로를 `--input`으로 전달한다.

| 필드 | 뜻과 사용 조건 |
|---|---|
| `schema`, `session`, `source` | `kkwak-vision-v1`, 실행별 식별자, camera / video / demo |
| `frame_index`, `capture_s` | 프레임 순번과 PC 단조 시계 기준 취득 시각(초). 영상 파일은 재생 중 읽은 시각이다. |
| `capture_status` | starting / ok / stopped / ended / error. ok 이외에는 자세를 사용하지 않는다. |
| `matrix`, `grid_shape` | 정수 격자와 [행 수, 열 수]. 왼쪽 위가 [0, 0]이다. |
| `map_version`, `map_valid`, `map_locked` | 지도 변경 번호, 완전한 지도와 유효 좌표계 여부, 색상 업데이트 잠금 여부 |
| `homography_status`, `geometry_invalid` | 좌표계 상태와 보드 재설정 필요 여부 |
| `robot_detected`, `pose_valid` | 마커 검출 여부와 보드 내부에서 사용 가능한 자세 여부 |
| `robot` | 미검출 시 null. 검출 시 아래 좌표와 보정 정보를 제공한다. |
| `camera_calibrated` | 렌즈 보정값을 적용했는지 표시한다. |

**위치 단위** — `robot.x_cells`는 왼쪽 경계에서 오른쪽으로, `robot.y_cells`는 위쪽 경계에서 아래로 잰 연속 좌표다. 단위는 칸이다. `row`, `col`은 정수 칸 번호이며 `heading_deg_clockwise_from_up`은 위 0°, 오른쪽 90°, 아래 180°, 왼쪽 270°다. 중앙 원점의 미터 단위가 필요하면 5×5, 한 칸 14 cm 기준으로 `x_m = (x_cells - 2.5) * 0.14`, `y_m = (2.5 - y_cells) * 0.14`를 적용한다.

| 코드 | -1 | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|---|---|
| 의미 | 미분류 | 꺼짐 | 장애물 | 경로 | 목표 | 수집 대상 |

- **PathPlanner 연결 예정** — 유효하고 잠긴 맵, 시작 칸과 방향을 읽는다. 맵이 바뀌면 기존 경로의 유효성을 다시 검사한다.
- **Observer 연결 예정** — 시각, 위치, 방향과 유효성 플래그를 사용한다. 수신 측에서 세션 변경, 중복 프레임, 지연, 비정상 종료로 남은 파일을 검사해야 한다. 기존 Studio의 공유 메모리 프로토콜과 다른 형식이다.
- **실기체 제어** — 이 패키지에는 제어 코드가 없다. 데모와 영상은 시험 입력이며 실제 구동에 사용하지 않는다. GUI 갱신 주기를 제어 주기로 사용하지 않는다.

### 파일 없이 같은 프로세스에서 호출

아래 코드는 `1_Vision/`에서 실행하는 예시다. 프레임 사이에 동일한 `Vision` 인스턴스를 유지해야 이력과 맵이 보존된다.

```python
import time
from vision import Vision

vision = Vision(source="demo")
frame, state = vision.demo(time.perf_counter)
print(state["matrix"], state["robot"])
# 카메라 연동 시 Vision(source="camera")를 한 번 생성한 뒤
# 관측마다 state = vision.process(bgr_frame, capture_s) 호출
```

## 5. 보정 및 테스트

기존 보정 파일은 원래 촬영 환경의 자료다. 카메라 또는 배치를 변경한 경우 `--raw`로 먼저 비교하고 필요하면 [대시보드 상단 보정 기능](../0_GUI/README.md)를 사용한다. 렌즈 보정은 `--calibration 경로`, 맵·높이 설정은 `--config 경로`로 교체한다. 카메라 보정 파일과 현재 영상의 종횡비가 다르면 원본 보정 코드가 입력을 거부할 수 있다.

```bash
python -m unittest discover -s 1_Vision/tests
```

합성 데모의 기준값은 5×5, 현재 칸 (2, 1), 방향 0°다. 입력 ZIP의 보정 촬영 이미지와 백업, 이전 실행의 임시 상태, Python 캐시는 배포본에서 제외했다. 기존 프로젝트의 보정 원본은 별도로 보관한다.
