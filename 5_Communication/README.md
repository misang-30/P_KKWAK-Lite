# 5_Communication

MotionController의 normalized_action 8개를 ESP32 OBS1 프로토콜로 전달하는 독립 모듈. GUI는 통신 방식만 선택하고 동일한 Communication API를 호출한다. GUI 및 펌웨어는 수정하지 않았다.

## 설치 및 안전한 확인

```bash
pip install -r requirements.txt
python -m unittest discover -s tests -v
python main.py --action ../4_MotionController/output/action.json
python main.py --mode usb --port COM3
```

Wi-Fi는 로봇 네트워크에 연결하고 환경변수 KKWAK_WIFI_KEY에 펌웨어와 동일한 32바이트 키를 64자리 hex로 설정한다. 키는 배포하지 않는다. `python main.py --mode wifi --host 192.168.4.1`은 HTTP 상태만 읽는다. CLI는 모터를 활성화하지 않는다.

## 규격 및 구조

- communication.py: USB/Wi-Fi 공통 API, 연결, 상태, 명시적 ARM, SET, HALT.
- core/protocol.py: UDP HMAC-SHA256 요청/응답 인증, 176바이트 제한.
- core/command_contract.py: 기존 Observer의 명령 변환 코드를 그대로 복사.
- USB 115200, OBS1 INFO/ARM/SET/HALT, ACK 검증. Wi-Fi UDP 42120, INFO challenge, ARM/SET/HALT, 동일 SET 재전송, HTTP /api/status.
- 첫 SET은 반드시 NEUTRAL. 이후 순번 증가. 펌웨어 watchdog 220ms, Wi-Fi는 조건에 따라 1000ms recovery hold 후 PWM OFF. 통신 실패 시 정지가 확인되지 않을 수 있으므로 물리 전원 차단 수단 필요.
- 기준각 [135,45,45,135,170,10,10,170], 스케일 [50,50,50,50,48,48,48,48], 10~170도 제한. 현재 각도에 누적하지 않는다. 기본 송신은 3도/명령 제한(새 안전 기본값, 원본 direct 모드와 다름). 기구 충돌 방지는 보장하지 않는다.

## GUI 통합 계약

`Communication('usb', port='COM3')` 또는 `Communication('wifi', host=..., key=...)`를 생성하고 connect(), get_status(), arm(confirm=True), send_action(action), stop(), disconnect()를 호출한다. 실제 구동 전 펌웨어의 stand 완료, PCA 정상, 기구 범위 및 카메라 상태 확인이 필요하다. ARM은 자동 stand를 실행하지 않는다. GUI에서 별도 제어 루프(원본 40ms 목표), 최신 관측 검증, 단일 송신 소유권, 정지 및 연결 전환 처리가 필요하다. 상태 조회는 제어 루프와 동시에 실행하지 않는다. stop 실패 시 정지 확인으로 표시하지 말 것. USB ACKQ, Wi-Fi ESTOP/PAUSE/DIAG, 자동 발견, 원본 카메라 기반 ARM 검증은 아직 구현하지 않았다. USB 포트 연결 자체가 보드 리셋을 유발할 수 있다.

## 검증 범위

첨부 KKWAK_Lite의 observer-usb.h, observer-wifi.h, observer-guard.h 및 command_contract.py 기반 재구현. 원본 Python transport는 첨부에 없었다. 실제 ESP32, USB, Wi-Fi, GUI 통합 및 제어 주기 검증은 미실시. 실물 구동 전 무부하 및 전원 차단 가능한 환경에서 검증해야 한다.
