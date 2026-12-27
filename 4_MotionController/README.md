# MotionController

kkwak_motion/controller.py의 predict가 상태 이력 4×38과 경로를 입력받습니다. 경로와 빨간 장애물은 로봇 기준으로 바뀌어 8×8 토큰에 담깁니다. latent_control.py의 Actor는 8개 정규화 명령을 출력합니다. 경로를 따라갈 때는 이전 경유점과 현재 목표점을 이용해 방향을 구합니다.

루트에서 `python 4_MotionController/main.py`를 실행하면 이 모듈의 output/action.json에 결과를 기록합니다. raw_actor는 원 출력, normalized_action은 -1~1로 제한한 값, relative_offset_rad는 중립 기준 상대각입니다. critic_value는 상태 가치 추정값입니다. 실제 전송 각도는 5_Communication이 중립값, 관절별 범위, 장치가 지원하는 변화량 제한을 적용해 계산합니다.

`python 5_Communication/main.py --action 4_MotionController/output/action.json`으로 장치를 열지 않고 변환 결과를 확인할 수 있습니다.
