# KKWAK Lite 실시간 실행기

Studio의 app/real_observer/drive.py를 Lite에 맞게 이식했습니다. 현재 카메라 위치와 맵을 읽고 PPO 경로를 계획한 뒤 Observer로 상태를 추정하고 Actor로 8개 서보 목표값을 계산합니다. 다음 주기에는 새 관측값과 이전 명령을 반영합니다. 주기 목표는 40 ms입니다. 실제 처리 속도는 PC와 카메라에 따라 달라집니다.

## 두 폴더만 교체하기

1. KKWAK_Lite(2) 기준으로 기존 runtime과 5_Communication을 프로젝트 밖에 백업합니다. 같은 이름의 새 폴더를 루트에 넣습니다. runtime/runtime처럼 중복되지 않게 합니다.
2. 기존 main.py, 0_GUI, 1_Vision, 2_PathPlanner, 3_Observer, 4_MotionController, 6_Robot은 유지합니다.
3. KKWAK_Lite 루트에서 다음을 실행합니다. Python 3.11 또는 3.12를 권장합니다. 기존 PyTorch가 있다면 설치 상태를 먼저 확인해도 됩니다.

```bash
python -m pip install -r runtime/requirements.txt
python -m runtime --self-test
```

마지막 줄에 PASS가 표시되면 가상으로 정지한 로봇의 위치를 반복 입력하여 경로와 8개 목표값 계산까지 확인한 것입니다. 실제 물리 이동, 경로 완주, 실시간 성능 인증까지 포함하지 않습니다. torch가 안 보이면 현재 사용하는 Python 환경을 확인합니다. 이 테스트에는 카메라와 로봇이 필요 없습니다.

## 실제 카메라로 Shadow 실행

기존 Vision 실행 환경에서 첫 번째 터미널을 엽니다.

```bash
python main.py --observer-export
```

GUI에서 실제 카메라를 시작하고 5×5 맵을 읽어 잠급니다. 25칸 전부 인식, 초록색 1칸, 로봇 마커 ID 10 검출을 확인하세요. GUI를 열어 둡니다. 데모와 녹화 영상은 실시간 관측 입력으로 사용할 수 없습니다.

두 번째 터미널에서 같은 프로젝트 루트로 이동하고 runtime을 설치한 환경을 사용합니다.

```bash
python -m runtime --seconds 10
```

기본 Shadow는 서보 명령을 전송하지 않습니다. runtime/logs의 JSONL에서 kind가 tick인 행의 requested_deg와 period_ms를 확인합니다. 카메라가 멈추거나 맵 잠금이 풀리면 예상대로 관측 오류가 발생할 수 있습니다. 1_Vision/output/observer_state.json의 갱신 여부를 먼저 확인합니다. 기본 관측 유효시간은 0.18초이고 보드 셀 간격은 X와 Y 모두 0.14m입니다. 실측이 다르면 --pitch-x와 --pitch-y에 미터 단위 값을 명시합니다.

## 통신 확인과 실물 모드

GUI에서 통신 설정을 저장하면 --gui-link가 1_Vision/config.json의 communication 항목을 읽습니다. 실행 중 설정 변경은 반영되지 않습니다. USB 포트는 비워 두지 마세요. Wi-Fi 키 위치는 5_Communication/README.md를 참고합니다. 아래의 ABCD는 예시이며 반드시 본인 로봇 ID로 교체합니다.

```bash
python 5_Communication/main.py --config --robot-id ABCD
```

실물 모드는 별도로 선택해야 합니다. 원본 255.2M의 pair.json에는 hardware_validated가 false입니다. 실물 구동은 여기서 시험하지 않았습니다. 기구 간섭, 서보 순서와 방향, 중립각, 전원 및 물리 차단 수단을 확인하고, 결함이 있는 장비에서는 구동하지 마세요. 확인 입력 MOVE 직후 자동 기립으로 관절이 움직일 수 있습니다. 아래 명령은 실행 형식 예시입니다.

```bash
python -m runtime --live --gui-link --robot-id ABCD --seconds 5
```

--gui-link 대신 --port COM3 또는 --host 192.168.4.1 중 하나를 지정할 수도 있습니다. Ctrl+C는 중단과 정지를 요청합니다. 정지 확인이 되지 않으면 물리적으로 서보 전원을 차단하세요. USB 정지 후 재개에는 다시 승인을 받도록 변경했습니다. Wi-Fi 자동 주소 변경은 사용하지 않으며 지정한 주소를 유지합니다. 펌웨어와 GUI 버튼은 변경하지 않았습니다. GUI 종료만으로 즉시 정지할 것이라고 가정하지 마세요.

## 어떤 파일을 읽으면 되나요?

- __main__.py는 통신 패키지를 연결하고 실행 모드를 선택합니다. __init__.py는 기존 main.py가 사용하는 ROOT와 simulate를 공개합니다.
- drive.py의 get_camera에서 맵과 시각을 검사하고 camera_packet.py가 셀 좌표를 미터로 바꿉니다. 위쪽 0도인 방향을 수학 좌표계의 라디안으로 변환합니다.
- planner.py는 기존 2_PathPlanner의 PPO 정책과 가중치를 사용합니다. drive.py의 RouteTracker가 진행 상황을 관리하고 spatial_guard.py에서 대체 경로를 계산합니다.
- camera_observer.py와 hybrid_observer.py는 상태를 추정합니다. latent_control.py는 최근 4개 상태와 주변 경로 및 장애물 정보를 받아 동작을 계산합니다.
- runtime/models에 Studio 기본 255.2M Actor와 Observer를 한 쌍으로 보관합니다. model_pair.py가 두 파일의 해시를 검사합니다. 모듈별 독립 실행을 보존하려고 3_Observer와 4_MotionController에 있던 200M 모델은 덮어쓰지 않았습니다.
- system.py는 기존 python main.py --simulate 호출용 단일 추론 테스트입니다. 기존 루트 기본값은 0.10m이므로 기존 모듈을 14cm 기준으로 확인할 때는 python main.py --simulate --pitch 0.14 0.14를 사용합니다. 이 경로는 200M입니다. 새 255.2M 실행은 python -m runtime입니다.
