# 0_GUI · KKWAK 모니터

카메라 영상과 5×5 맵, 로봇의 위치·방향을 **읽기 전용**으로 표시한다. 카메라는 [1_Vision](../1_Vision/README.md)이 열고, 이 화면은 Vision이 만든 파일만 읽는다. 창을 닫아도 인식 프로세스가 종료되지 않는다.

## 1. 첫 실행

두 폴더를 나란히 두고 `KKWAK_Lite` 루트에서 실행한다. Windows Git Bash, Conda 환경 이름은 `kkwak` 기준이다.

```bash
conda activate kkwak
python 1_Vision/main.py --demo
python 0_GUI/main.py
```

데모는 합성 영상을 한 번 처리하고 종료된다. 모니터에는 **DEMO · 정지 화면**, 현재 칸 **(2, 1)**, 방향 **0°**가 표시된다. 행과 열은 0부터 센다.

실시간으로 볼 때는 모니터 창을 열어 둔 채 두 번째 터미널에서 실행한다.

```bash
conda activate kkwak
python 1_Vision/main.py --camera 0
```

첫 터미널에서 카메라를 먼저 시작하고 두 번째 터미널에서 모니터를 열어도 된다. 카메라 종료는 Vision 터미널에서 Ctrl+C로 한다.

## 2. 화면 읽기

| 영역 | 표시 내용 |
|---|---|
| 상단 상태 | CAMERA는 실시간 입력, VIDEO는 파일 재생, DEMO는 합성 이미지다. |
| 왼쪽 | 카메라 또는 테스트 영상의 원본 미리보기와 프레임 번호 |
| 오른쪽 | 인식한 맵, 잠금 상태, 로봇 중심과 방향 화살표 |
| 하단 | 현재 칸 (행, 열), 연속 좌표 X/Y, 위쪽 기준 시계방향 각도, 좌표 변환 상태 |

| 표시 | 의미 |
|---|---|
| ? / 0 | 미분류 / 꺼진 칸 |
| 1 / 2 | 빨간 장애물 / 흰 이동 경로 |
| 3 / 4 | 초록 목표 / 파란 수집 대상 |
| 추적 대기 | 유효한 로봇 위치가 없다. 이전 프레임의 화살표를 지운다. |
| 맵 확인 필요 | 좌표 변환이 유효하지 않거나 미분류 칸이 남아 있다. |
| 수신 지연 | 실시간 또는 영상 프레임이 1초 넘게 갱신되지 않았거나 시각이 유효하지 않다. 마지막 화면을 숨긴다. |

1초 기준은 화면 표시용이다. 로봇 제어의 정지 기준으로 사용하지 않는다.

## 3. 파일과 책임

| 경로 | 기능 |
|---|---|
| [main.py](main.py) | 파일 변경 감지, JPEG 디코딩, Tkinter 화면, 위치·방향 표시, 지연 및 종료 상태 처리 |
| [runtime_support.py](runtime_support.py) | Windows Conda 환경의 Tcl/Tk 경로 설정 |
| [tests/test_monitor.py](tests/test_monitor.py) | 수신 지연, 정지·데모 구분, 파일을 변경하지 않는지 검사 |
| [tools/workbench.py](tools/workbench.py) | 기존 대시보드를 보정·진단용으로 보존한 별도 도구 |
| [tools/tests/](tools/tests/) | 기존 보정, 맵 초기화, 연결 복구 등 회귀 검사 |

기본 모니터에는 카메라 제어, 보정, 맵 편집, 게임 판정, 경로 계획, 모터 명령이 없다. `main.py`는 Pillow와 Tkinter를 사용하며 OpenCV를 불러오지 않는다.

## 4. 데이터 연결과 진단

기본 입력은 `1_Vision/output/live/monitor.json`이다. 한 파일에 같은 프레임의 JPEG와 맵, 자세가 함께 저장된다. 모니터는 약 90 ms마다 변경 여부를 확인한다. 다른 디렉터리를 사용하면 Vision의 `--out`과 GUI의 `--input`을 일치시킨다.

```bash
python 1_Vision/main.py --demo --out ./test_feed
python 0_GUI/main.py --input ./test_feed --check
python 0_GUI/main.py --input ./test_feed
```

`--check`는 창을 열지 않고 파일 한 개를 읽어 입력 상태, 이미지 크기와 로봇 정보를 출력한다. 기본 화면이 계속 대기 중이면 경로와 Vision의 실행 상태를 확인한다. `--no-preview`로 실행한 경우 영상 전송이 꺼져 있다.

## 5. 기존 보정 기능이 필요할 때

아래 도구는 카메라를 직접 연다. 동일한 카메라를 쓰는 Vision을 먼저 종료한다. 도구에서 저장한 설정은 Vision 재시작 후 적용한다.

```bash
python 0_GUI/tools/workbench.py --config 1_Vision/config_5x5.json
```

원본의 렌즈 보정, 수동 4점 선택, 마커 배치, 중심·높이 보정, 정지 영상 검사, 결과 저장과 기존 수집 표시를 유지했다. 도구의 전용 출력은 `1_Vision/output/`에 저장되며 기본 모니터의 `live/` 입력과 분리된다. 도구 실행에만 1_Vision의 코드와 OpenCV가 필요하다.

## 6. 테스트

```bash
python -m unittest discover -s 0_GUI/tests
python -m unittest discover -s 0_GUI/tools/tests
```
