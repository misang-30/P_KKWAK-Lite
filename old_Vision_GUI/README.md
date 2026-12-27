# 1_VisionGUI — KKWAK Lite 카메라 인식 모듈

카메라 영상에서 게임판의 각 칸을 분류하고 로봇의 위치와 방향을 추적한다. GUI에서 원본 영상과 원근을 보정한 게임판을 확인하고, 인식 결과를 JSON으로 저장할 수 있다.

**처음 실행할 때는** [Dashboard/main.py](Dashboard/main.py)의 데모를 사용한다. **인식 코드를 읽을 때는** 같은 파일에서 `BoardTracker`, `MapReader`, `save_output` 순으로 따라가면 게임판 검출부터 결과 저장까지 확인할 수 있다.

## 1. 실행 방법

Windows Git Bash에서 `KKWAK_Lite` 루트를 기준으로 실행한다. 먼저 Python 3.12와 NumPy, OpenCV contrib, Pillow가 설치된 Conda 환경을 활성화한다.

```bash
conda activate kkwak
cd 1_VisionGUI
python Dashboard/main.py --demo
```

이후 명령은 모두 `1_VisionGUI/` 안에서 실행한다. 데모는 합성 영상으로 동작하므로 카메라와 로봇을 연결할 필요가 없다.

| 목적 | 명령 |
|---|---|
| 기본 카메라와 5×5 설정 사용 | `python Dashboard/main.py --camera 0 --config config_5x5.json` |
| 두 번째 카메라 선택 | `python Dashboard/main.py --camera 1 --config config_5x5.json` |
| 맵 상태와 Observer 관측값 자동 저장 | `python Dashboard/main.py --config config_5x5.json --auto-export --observer-export` |
| 명령행 옵션 확인 | `python Dashboard/main.py --help` |
| 회귀 테스트 실행 | `python -m unittest discover -s tests` |

> **실행 파일 선택** — [run_cvgame.py](run_cvgame.py)는 기존 Studio의 단일 실행 관리와 타이머 설정을 담당한다. 현재 분리된 폴더에는 이 파일이 가져오는 `real_observer.timing`이 없다. 독립 실행 시 위 명령처럼 `Dashboard/main.py`를 직접 사용하고, 같은 출력 파일을 쓰는 GUI를 여러 개 동시에 실행하지 않는다.

## 2. 내부 폴더 구성

```text
1_VisionGUI/
├── Calibration/            카메라 왜곡 및 로봇 높이 보정
├── Dashboard/              GUI와 영상 처리 흐름
├── Mapper/                 마커 검출 및 좌표 변환
├── markers/                인쇄용 ArUco 이미지
├── output/                 예제 맵과 인식 결과
├── tests/                  회귀 테스트
├── __pycache__/            Python이 자동 생성하는 캐시
├── config_5x5.json         5×5 게임판 설정
├── config.example.json     설정 작성 예시
├── performance.py          처리 주기와 스레드 설정
├── run_cvgame.py           기존 Studio 실행기
├── runtime_support.py      Tcl/Tk 경로 설정
└── README.md
```

### Calibration — 촬영 환경 보정

| 파일 또는 폴더 | 역할 |
|---|---|
| [calibration.py](Calibration/calibration.py) | 체스보드 코너를 검출해 카메라 내부 파라미터와 왜곡 계수를 계산하고 영상에 적용한다. |
| [height_correction.py](Calibration/height_correction.py) | 로봇 마커가 게임판보다 높은 위치에 부착돼 발생하는 평면 좌표 오차를 보정한다. |
| `camera_calibration.json` | 카메라 보정 결과를 저장한다. |
| `robot_height_correction.json` | 로봇 위치 보정에 필요한 측정값과 설정을 저장한다. |
| `captures_*/`, `camera_calibration_backup_*.json` | 보정용 촬영 자료와 이전 보정값을 보관한다. |

카메라 렌즈 보정과 로봇 높이 보정은 별개다. 보정 표본이 현재 보드 영역을 충분히 포함하지 못하면 높이 보정이 비활성화될 수 있다. 이 경고가 나오면 현재 보드 규격과 촬영 위치를 확인하고 해당 배치에서 다시 측정한다.

### Dashboard — 영상 처리와 사용자 인터페이스

[main.py](Dashboard/main.py)가 카메라 입력, Tkinter 화면, 맵 인식, 로봇 추적과 결과 저장을 연결한다. 칸 색상 분류를 수정할 때는 이 파일의 `MapReader`부터 확인한다.

| 코드 위치 | 확인할 내용 |
|---|---|
| `main()` | 명령행 인자, 설정 파일, GUI 초기화 |
| `CvGameApp` | 카메라 연결, 데모, 맵 초기화·불러오기, 화면 갱신과 저장 |
| `MapReader` | 칸별 색상 판정, 인식 이력과 맵 행렬 관리 |
| `draw_rectified()` | 원근 보정된 게임판 위에 인식 결과 표시 |
| `save_output()` | 현재 상태와 맵, CSV, 미리보기 이미지 저장 |

### Mapper — 게임판과 로봇의 위치 계산

| 파일 | 역할 |
|---|---|
| [aruco_detector.py](Mapper/aruco_detector.py) | ArUco 마커를 생성·검출하고 영상에 표시한다. |
| [board_setup.py](Mapper/board_setup.py) | 보드 꼭짓점과 마커 순서를 확인하고 미리보기 좌표를 원본 영상 좌표로 바꾼다. |
| [homography.py](Mapper/homography.py) | `BoardTracker`가 보드 경계를 추적하고 영상과 게임판 사이의 원근 변환을 계산한다. |
| [stable_geometry.py](Mapper/stable_geometry.py) | 보드 형상과 코너 측정값의 일관성을 확인해 좌표 변환을 안정화한다. |
| [robot_pose_geometry.py](Mapper/robot_pose_geometry.py) | 보정된 마커의 중심과 방향을 계산하고 로봇 자세의 흔들림을 줄인다. |

### markers — 인쇄용 마커

기본 이미지의 보드 마커는 좌상단부터 시계 방향으로 **0, 1, 2, 3**이다. 로봇용 이미지는 `aruco_10_robot.png`, 모아 인쇄할 시트는 [aruco_sheet.png](markers/aruco_sheet.png)다. 실제 배치는 설정의 `board_marker_ids`와 `robot_marker_id`를 확인한다.

### output — 입력용 맵과 실행 결과

| 파일 | 용도 |
|---|---|
| `exam.json`, `expert.json` | 불러와 사용할 수 있는 게임판 행렬과 범례 |
| `state.json` | 맵 잠금 여부, 칸별 판정, 로봇 상태와 파란 칸 수집 현황 |
| `observer_state.json` | 실시간 카메라의 촬영 시각, 프레임 번호, 로봇 자세, 추적 품질 등 Observer 입력 |
| `map.json`, `grid_codes.csv`, `grid_labels.csv` | 전체 결과 저장 시 생성되는 맵과 숫자·문자 형식의 격자 데이터 |
| `latest_camera_overlay.png`, `latest_rectified.png` | 전체 결과 저장 시 생성되는 원본 영상 오버레이와 원근 보정 화면 |
| `*.tmp.*` | 저장 중 사용하는 임시 파일. 다른 모듈은 최종 JSON을 읽는다. |

`--auto-export`는 잠긴 유효 맵의 상태를 주기적으로 저장한다. `--observer-export`는 실시간 카메라 관측값을 내보낸다. Windows에서 기존 `real_observer.camera_channel`을 사용할 수 없으면 JSON 파일로 전달한다. 기존 결과 파일이 남아 있을 수 있으므로 읽는 쪽에서 프레임 번호와 촬영 시각이 갱신되는지 확인한다.

### tests — 기능별 회귀 검사

| 파일 | 검사 대상 |
|---|---|
| `test_r24_marker_cache.py` | 마커 검출 이력과 캐시 |
| `test_regressions.py` | 기존 동작의 회귀 여부 |
| `test_resource_budget.py` | 처리 자원과 성능 설정 |
| `test_studio_homography.py` | 보드 원근 변환과 안정화 |
| `test_tracking_enhanced.py` | 로봇 추적과 자세 처리 |

## 3. 설정과 데이터 흐름

`--config`를 생략하면 모듈 루트의 `config.json`을 찾고, 없으면 코드 기본값을 사용한다. [config_5x5.json](config_5x5.json)을 사용하려면 명령에 직접 지정한다. 행과 열은 `--rows`, `--cols`가 우선하며 기본값은 각각 5다. 자동 저장 옵션도 실행할 때 지정한다.

```mermaid
flowchart TD
    A[카메라 또는 합성 영상] --> B[렌즈 보정과 마커 검출]
    B --> C[게임판 좌표 변환]
    C --> D[칸별 색상 분류]
    C --> E[로봇 중심과 방향 추정]
    D --> F[GUI 표시와 상태 갱신]
    E --> F
    F --> G[맵과 게임 상태 저장]
    F --> H[실시간 관측값 내보내기]
```

### 게임판 행렬 읽기

`matrix[row][col]`은 좌상단을 `[0][0]`으로 사용한다. 행은 아래로, 열은 오른쪽으로 증가한다. 5×5 게임판의 중앙은 `matrix[2][2]`다.

| 코드 | 레이블 | 의미 |
|---:|---|---|
| -1 | UNKNOWN | 미확정 |
| 0 | OFF | 꺼진 칸 |
| 1 | RED_OBSTACLE | 빨간 장애물 |
| 2 | WHITE_PATH | 흰색 이동 경로 |
| 3 | GREEN_GOAL | 초록색 목표 |
| 4 | BLUE_COIN | 파란색 수집 대상 |

## 4. 다음 모듈과 연결할 때

- **2_PathPlanner** — `state.json`의 `map_locked`, `capture_status`, `matrix`, `robot`을 함께 확인한다. 미확정 칸을 이동 가능한 칸으로 간주하지 않는다.
- **3_Observer** — `observer_state.json`의 `capture_s`, `frame_index`, `robot`, `tracking_quality`를 확인한다. 이전 프레임이 반복되면 새 관측값으로 처리하지 않는다.

첫 통합 단계에서는 보드의 네 모서리와 로봇의 실제 방향을 화면과 대조한 뒤, 경로 계획기가 반환한 칸을 같은 영상 위에 표시한다.
