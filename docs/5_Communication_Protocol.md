# 5. Communication | USB와 Wi-Fi 제어 세션

[목차](0_System_Architecture.md) · [다음 장](6_Robot_Hardware.md)

GUI에서 저장한 연결 방식에 따라 PC가 사용할 통신 경로가 달라진다. 두 경로 모두 동일한 순서의 관절 목표 8개를 사용한다. **응답을 받았다는 사실과 실제 관절이 목표에 도달했다는 사실은 별개다.**

## 어떤 값이 필요한가

| 항목 | 용도 | 관리 방법 |
|---|---|---|
| 로봇 ID | 제어할 장치 식별. LCD의 장치명에 표시되는 4자리 16진수 | GUI의 로봇 ID에 입력한다. 문서의 ABCD는 예시다. |
| USB 포트 또는 Wi-Fi 주소 | PC가 접속할 장치 위치 | GUI에서 선택하고 저장한다. |
| Wi-Fi 접속 정보 | 무선 네트워크에 접속 | 개인 설정인 `hotspot-config.h` 등은 공개하지 않는다. |
| Observer 공유 키 | 제어 요청과 응답 인증 | PC와 펌웨어 양쪽에 일치하는 설정이 필요하다. |

LCD에 표시된 네 자리 ID만으로 인증 키를 대체할 수 없다. PC는 `KKWAK_WIFI_KEY` 환경 변수 또는 `5_Communication/.observer_secrets/wifi_key.hex`를 사용한다. [키 로더](../5_Communication/kkwak_comm/wifi/wifi_key.py)에서 우선순위와 형식을 확인한다. 펌웨어 쪽 로컬 설정은 `observer-wifi-key.local.h`다. 실제 키와 접속 설정은 저장소 밖에 별도로 백업한다. 새로 만든 PC 키는 기존 장치와 자동으로 일치하지 않는다.

## 연결만 점검하기

프로젝트 루트에서 현재 연결에 맞는 **한 가지**를 실행한다. 포트, IP, ID는 실제 장치에 맞춘다. GUI 제어 세션은 먼저 종료한다.

```bash
python main.py --check-link --robot-id ABCD
python main.py --check-link --port COM3 --robot-id ABCD
python main.py --check-link --host 192.168.4.1 --robot-id ABCD
```

첫 줄은 GUI 저장 설정을 사용한다. USB는 포트와 대상 장치를 확인한다. Wi-Fi에서 [모듈 단독 점검](../5_Communication/main.py)의 `--mode wifi --host`는 HTTP 상태 조회다. 루트의 Wi-Fi 점검은 인증된 UDP 진단과 INFO 응답까지 확인한다. 웹 상태 화면이 열려도 UDP 인증이 실패할 수 있다.

## 제어 세션 내부 동작

| 단계 | [USB](../5_Communication/kkwak_comm/usb/transport.py) | [Wi-Fi](../5_Communication/kkwak_comm/wifi/wifi_transport.py) |
|---|---|---|
| 연결 | 115200 직렬 통신, OBS1 메시지 | 로컬 IPv4, UDP 42120 |
| 상태 조회 | INFO와 READY | DIAG와 INFO, 응답 식별값과 challenge 확인 |
| 제어 승인 | ARM으로 세션 토큰 설정 | challenge와 토큰을 이용해 ARM |
| 목표 갱신 | SET 후 토큰과 순번에 맞는 ACK 확인 | 인증된 요청과 응답의 순번 확인 |
| 응답 누락 | ACKQ로 적용 여부 조회 | [비동기 처리](../5_Communication/kkwak_comm/wifi/async_wifi.py)에서 기한과 같은 순번을 지켜 재시도 |
| 종료 | HALT와 HALTED 확인 | 정지 요청과 인증된 응답 확인 |

위 명칭은 코드 흐름을 요약한 것이다. Wi-Fi는 HMAC-SHA256으로 요청과 응답의 무결성과 인증을 확인한다. 네트워크 비밀번호와 제어 메시지 인증 키의 용도가 다르다.

[세션 코드](../5_Communication/kkwak_comm/session.py)에서 `send_action`의 기본 step은 3이다. [단독 각도 변환](../5_Communication/main.py)은 step 0을 사용한다. 실시간 루프에서는 지원 범위와 전송 기한까지 확인한다. 같은 입력이라도 직전 명령과 제한 방식에 따라 다음 목표가 달라질 수 있다.

## 장애를 좁히는 순서

1. USB 포트를 찾지 못하면 운영체제의 포트 번호와 다른 프로그램의 점유 여부를 확인한다.
2. Wi-Fi 상태 조회부터 실패하면 네트워크와 주소를 확인한다. HTTP만 성공하면 UDP 경로, 장치 ID, 로컬 키 설정을 확인한다.
3. 연결이 되더라도 `pcaReady=false`이면 서보 드라이버 초기화부터 점검한다.
4. 정지 응답이 확인되지 않으면 이미 멈췄다고 가정하지 않는다. 물리적 전원 차단 수단을 사용하고 원인을 확인한다.
