# 0_GUI · CVgame 맵 인식 및 보정

기존 CVgame 대시보드의 화면 구성과 조작 순서를 유지한다. [1_Vision](../1_Vision/README.md)과 같은 상위 폴더에 두고 프로젝트 루트에서 실행한다.

## 실행

```bash
conda activate kkwak
python 0_GUI/main.py
```

처음 환경을 구성할 때는 `python -m pip install -r 1_Vision/requirements.txt`로 의존성을 설치한다. 카메라 없이 시험하려면 **데모 테스트**를 누르거나 `python 0_GUI/main.py --demo`로 시작한다.

## 실시간 확인

1. 카메라 번호를 입력하고 **카메라 시작**을 누른다. 같은 카메라를 사용하는 다른 프로그램은 먼저 종료한다.
2. 로봇을 올리기 전에 맵 전체와 모서리 마커를 보여 준다. 마커가 없다면 **맵 영역 4점 지정**을 누르고 좌상, 우상, 우하, 좌하 순으로 선택한다.
3. 색상 행렬과 맵 잠금 상태를 확인한 다음 로봇을 올린다. 보드가 바뀌면 **맵 다시 읽기**를 사용한다.
4. **결과 저장**으로 현재 결과를 기록하고 **입력 중지**로 카메라를 해제한다.

| 화면 | 확인할 내용 |
|---|---|
| 왼쪽 원본 영상 | ArUco 검출과 게임판 외곽이 실제 영상에 맞는지 확인한다. |
| 가운데 정면 보정 | 위에서 본 맵 위에 로봇 중심과 방향 화살표를 표시한다. |
| 오른쪽 색상 행렬 | 칸별 색상과 코드, 로봇 R, 행·열, 방향, 파랑 수집 현황을 표시한다. |

행과 열은 좌상단 (0, 0)에서 시작한다. 방향은 위쪽 0°에서 시계 방향으로 증가한다. 데모에서는 (2, 1), 0°가 표시된다.

## 코드 구성

- [main.py](main.py)에서 입력 선택, 프레임 갱신, 맵 잠금 조작, 보정 설정, 수집 현황과 화면 표시를 담당한다. 사진과 영상 파일도 상단 버튼으로 불러온다.
- [runtime_support.py](runtime_support.py)는 Tk 실행 환경을 준비한다.
- [capture.py](../1_Vision/capture.py)가 카메라를 열며 [vision_core.py](../1_Vision/vision_core.py)의 `read_one_frame`이 프레임을 분석한다. GUI가 같은 프로세스에서 직접 호출하므로 별도의 Vision 실행이나 중간 파일이 필요 없다.
- [results.py](../1_Vision/results.py)는 결과 파일 저장을 담당한다. `--auto-export`는 잠긴 유효 맵의 상태를 주기적으로 내보낸다. `--observer-export`는 실시간 카메라 관측을 JSON으로 기록한다.
- [monitor.py](monitor.py)는 Vision 단독 실행 시에만 사용하는 선택형 읽기 전용 모니터다.

## 테스트

```bash
python -m unittest discover -s 0_GUI/tests
```
