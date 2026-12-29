# KKWAK Lite

외부 카메라로 5×5 LED 보드와 로봇을 관측하고, 경로 정책과 보행 정책을 연결해 ESP32의 서보 8개를 제어하는 Python 프로젝트입니다. 실제 구동 없이도 합성 관측값으로 전체 추론 경로를 확인할 수 있습니다.

## 처음 실행하기

기존 프로젝트와 다른 폴더에 압축을 풀고 이 문서가 있는 폴더에서 실행하세요. 기존 .git, 로컬 통신 키, 기기별 설정은 원본에 보관합니다. 자신의 저장소에 반영할 때에는 삭제된 파일이 남지 않도록 기존 소스 폴더를 백업 후 교체합니다.

```bash
conda create -n kkwak_lite python=3.12 -y
conda activate kkwak_lite
python -m pip install -r requirements.txt
python main.py --test
```

마지막 줄의 PASS는 합성 관측값으로 경로를 만들고 여러 주기에 걸쳐 8개 목표 각도를 계산했다는 의미입니다. 가상 로봇은 같은 위치에 있으므로 완주 시험은 아닙니다. GPU는 필수가 아닙니다. GUI에는 Tk와 데스크톱 화면이 필요합니다.

| 명령 | 용도 | 로봇 명령 |
|---|---|---|
| `python main.py` | 카메라 대시보드와 로봇 제어 탭 | 시작 시 없음 |
| `python main.py --demo` | 합성 영상으로 화면 확인 | 없음 |
| `python main.py --test` | 가상 관측값으로 반복 추론 | 없음 |
| `python main.py --simulate` | 모듈별 독립 실행과 JSON 변환 확인 | 없음 |
| `python main.py --shadow --seconds 10` | GUI에서 출력 중인 실시간 관측값으로 추론 | 없음 |
| `python main.py --check-link --robot-id ABCD` | GUI에 저장한 USB 또는 Wi-Fi 연결 점검 | 조회만 |

ABCD는 예시입니다. 실제 로봇의 4자리 16진수 ID를 입력하세요. GUI와 CLI에서 동시에 제어 세션을 열지 마세요.

## GUI 순서

1. 대시보드에서 카메라를 연결합니다. 보드와 ID 10 마커가 보이는지 확인합니다.
2. 맵을 읽고 25칸과 초록 목표 1칸을 확인한 뒤 잠급니다. 보드 크기와 렌즈 보정은 실제 장비에 맞춰 확인합니다.
3. 로봇 제어 탭에서 Shadow 20초를 실행합니다. 목표 칸, 관측 지연, 관절별 각도는 계산값입니다. 보드에서 마커를 옮기면 경로 진행을 관찰할 수 있습니다.
4. 대시보드에서 통신 설정을 저장합니다. 로봇 제어 탭에서 ID를 넣고 통신 점검을 실행합니다. Wi-Fi에는 [인증키 설정](5_Communication/README.md)이 필요합니다.

**실물 주행은 검증되지 않았습니다.** 기본 모델의 pair.json에도 hardware_validated가 false입니다. 파손된 전원부나 충돌하는 관절이 있는 상태에서 구동하지 마세요. 전원 차단 수단, 기구 간섭, 서보 순서와 방향, 중립각을 확인한 뒤에만 실물을 시험하세요. Auto와 5초 시험은 MOVE 승인 직후 기립이 시작될 수 있습니다. Auto는 시간 제한이 없습니다. Wi-Fi Manual은 승인 후 방향키나 화면 버튼으로 움직이고 놓으면 서보 출력을 끕니다. [조작 방법](0_GUI/README.md)을 확인하세요. 5초는 제어 예산이며 준비와 정지 시간은 별도입니다. 정지 요청은 소프트웨어 요청이므로 정지 확인 실패 시 물리적으로 전원을 차단하세요. GUI는 실제 서보 위치를 측정하지 않습니다.

## 코드 읽는 순서

| 폴더 | 담당 |
|---|---|
| [0_GUI](0_GUI/README.md) | 카메라 화면, 통신 설정, 제어 프로세스 시작·중단 |
| [1_Vision](1_Vision/README.md) | 보드 보정, 마커와 색상 검출, 프레임 시각 기록 |
| [2_PathPlanner](2_PathPlanner/README.md) | PPO 경로 계획과 경유점 추적 |
| [3_Observer](3_Observer/README.md) | 이전 명령과 관측 이력으로 자세 및 38차원 상태 추정 |
| [4_MotionController](4_MotionController/README.md) | 상태 이력과 주변 경로로 관절 8개 명령 생성 |
| [5_Communication](5_Communication/README.md) | 목표 각도 변환, 장치 상태 및 수신 확인 |
| [6_Robot](6_Robot/README.md) | ESP32 펌웨어와 하드웨어 자료 |
| [runtime](runtime/README.md) | 세션, 시간과 안전 조건, 모듈 연결 |
| [training](training/README.md) | 교육용 PPO와 기존 공동학습 자료 |

[구조와 데이터 흐름](docs/0_System_Architecture.md) · [검증 범위](docs/verification.md)

## 설정과 장비별 파일

- config/runtime.json에 14cm 셀 간격, 관측 제한 0.18초, 기본 모델 경로를 모았습니다. 1_Vision의 카메라 보정값은 장비별로 확인하세요. 기존 output/calibration의 최근 렌즈 보정은 1_Vision/Calibration/current.json으로 보존했습니다. 새로 보정하면 새 파일이 우선입니다.
- 실행 시 models/D_joint_path_255200000의 actor.pt, observer.pt와 pair.json을 함께 사용합니다. PPO는 2_PathPlanner/models에 있습니다. training의 과거 체크포인트는 주행 시 로드하지 않습니다.
- 기존 펌웨어를 다시 설치할 필요는 없습니다. 펌웨어를 별도로 빌드할 경우 원본의 hotspot-config.h와 observer-wifi-key.local.h를 같은 스케치 폴더로 복원하세요. 네트워크 설정용 빈 예제만 포함합니다. 공개 전에 로봇 자료와 학습 모델의 배포 권한도 확인하세요.
