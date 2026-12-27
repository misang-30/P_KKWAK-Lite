# Runtime 통합 실행 계층
프로젝트 루트에 main.py와 runtime/을 복사한다. 기존 모듈은 수정하지 않는다.

- `python main.py`: 기존 KKWAK Studio GUI 실행 (기존 Vision 기능 유지).
- `python main.py --demo`: 기존 GUI 합성 영상 모드.
- `python main.py --simulate`: PathPlanner → Observer → MotionController → Communication 각도 변환의 오프라인 단일 제어 틱 검증.
- `python main.py --simulate --pitch 0.10 0.10`: 셀 간격 x/y (m). 기본 0.10은 시험 가정이며 실제 맵 측정값이 아니다.
- `python main.py --simulate --map 경로.json`: matrix/start/direction 형식의 맵 사용.

현재 Python 환경에 각 모듈의 requirements.txt 의존성을 설치해야 한다. GUI에는 Vision/GUI 의존성도 필요하다. subprocess를 사용해 각 모듈의 core 패키지 이름 충돌을 방지한다. 결과는 output/runtime_report.json에 저장한다. 임시 파일을 통해 전달하며 기존 output은 변경하지 않는다.

오프라인 시험은 시작 셀의 합성 카메라 관측 4개를 생성한다. 실제 Vision 출력, 물리 시뮬레이션, 실시간 제어, GUI 버튼 연결, USB/Wi-Fi 전송 및 ARM은 구현하지 않았다. 명령 변환은 기존 Communication CLI의 direct preview이며 실제 송신값과 동일하다고 보장하지 않는다. 원본 경로 중심 좌표식을 사용하고 이동 방향을 heading으로 지정하는 시험용 변환이다. 실제 운용 전 좌표계, 경로 진행 관리, ACK 기반 상태 갱신, watchdog, 비상정지 및 기구적 안전 검증이 필요하다. subprocess 방식은 40ms 실시간 운용용이 아니다.
