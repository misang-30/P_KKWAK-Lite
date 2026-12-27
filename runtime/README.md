# 실행기의 역할

루트 main.py가 GUI와 명령행 실행을 나눕니다. GUI는 카메라를 한 번 열고 별도 프로세스로 추론을 실행합니다. 모듈별 main.py는 독립 실습과 --simulate 전용입니다.

1. drive.py가 인자와 모델 쌍을 검증합니다. 실물 모드에는 장치 ID 확인, 단일 실행 잠금, MOVE 승인이 추가됩니다.
2. safety.py와 camera_packet.py가 1_Vision/output/observer_state.json의 시각, 잠긴 맵, 마커와 좌표를 검사합니다. 최신 파일을 읽어도 원래 촬영 시각은 바뀌지 않습니다.
3. planner.py가 숫자로 시작하는 2_PathPlanner 패키지를 불러옵니다. RouteTracker가 목표 칸을 관리합니다.
4. pipeline.py가 3_Observer의 Observer와 4_MotionController의 MotionController를 연결합니다. control_loop.py에서 모델을 한 번 로딩하고 관측마다 이력을 갱신합니다.
5. deadlines.py가 남은 전송 시간을 계산합니다. 5_Communication이 ACK를 확인한 후 이전 명령을 갱신합니다. Shadow에서는 계산만 수행합니다.
6. operator_input.py는 GUI 승인과 정지 요청을 받습니다. GUI 프로세스의 입력 스트림이 닫히면 중단을 요청합니다. 제어 세션은 finally에서 정지를 시도합니다. USB 복구 시 카메라 재확인 및 별도 승인이 필요합니다.

목표 주기는 40ms입니다. 실제 주기는 runtime/logs의 JSONL 파일에서 kind가 tick인 행의 period_ms로 확인합니다. camera_age_s는 초, observer_ms와 policy_ms는 밀리초입니다. requested_deg는 목표값이고 ack_s는 응답 시각입니다. Shadow에서는 ack_s가 비어 있습니다. 시스템 부하와 USB·Wi-Fi 지연에 따라 목표 주기를 초과할 수 있습니다.

실행 예제는 [루트 문서](../README.md)를 참조하세요. 기존 python -m runtime --self-test와 python -m runtime --seconds 10도 지원합니다. CLI 실물 모드는 --live와 실제 --robot-id가 필요하고, --port 또는 --host를 생략하면 루트 실행기가 GUI 저장 설정을 사용합니다. GUI 정지는 GUI에서 시작한 세션만 대상으로 합니다.
