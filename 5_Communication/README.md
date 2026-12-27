# KKWAK Lite 통신 모듈

PC가 계산한 8개 관절 목표값을 ESP32와 주고받는 모듈입니다. Studio의 OBS1 통신을 이식했습니다. USB는 시리얼 115200 baud, Wi-Fi는 로컬 IPv4와 UDP 42120을 사용합니다. HTTP는 로봇 상태 확인과 기립 준비에 사용합니다.

## 설치 및 점검

기존 5_Communication을 프로젝트 밖으로 백업하고 같은 위치에 새 폴더를 둡니다. runtime도 함께 교체합니다. 아래 명령은 KKWAK_Lite 루트에서 실행합니다.

```bash
python -m pip install -r 5_Communication/requirements.txt
python 5_Communication/main.py --action 4_MotionController/output/action.json
```

action.json이 없다면 먼저 4_MotionController/main.py를 해당 모듈의 환경에서 실행하세요. 위 변환은 장치를 열지 않습니다. sent가 false이면 정상입니다. target_deg는 명령할 각도이며 엔코더 측정값과 다릅니다. R1 R2 L1 L2 R3 R4 L3 L4 순서의 normalized_action을 사용합니다. 각 값은 중립값에 스케일을 곱한 오프셋을 더하고 10~170도 범위로 제한합니다. 이 범위는 기구 간섭까지 보장하지 않습니다.

아래 명령은 각각 별도로 사용할 수 있는 읽기 전용 점검입니다. COM3과 IP는 실제 설정으로 바꿉니다. --config는 GUI에서 통신 설정을 저장한 다음 사용합니다.

```bash
python 5_Communication/main.py --mode usb --port COM3
python 5_Communication/main.py --mode wifi --host 192.168.4.1
python 5_Communication/main.py --config
```

USB 기본 점검은 INFO, Wi-Fi 기본 점검은 HTTP 상태 조회입니다. Wi-Fi HTTP 조회 성공만으로 UDP 인증을 확인할 수 없습니다. --robot-id 뒤에 실제 4자리 16진수 ID를 붙이면 USB는 장치 ID와 유휴 상태를 검사하고 Wi-Fi는 HTTP와 서명된 DIAG의 부팅 ID를 대조합니다. pcaReady는 드라이버 준비, standReady는 기립 준비, observerActive는 기존 제어 세션 활성 여부입니다. CLI에서는 기립이나 모터 구동을 요청하지 않습니다.

## Wi-Fi 인증키

기존 Studio의 app/.observer_secrets/wifi_key.hex 중 해당 로봇과 페어링된 파일을 로컬 5_Communication/.observer_secrets/wifi_key.hex 위치에 둡니다. 64자리 16진수 환경 변수 KKWAK_WIFI_KEY가 있으면 우선 적용합니다. 키와 펌웨어 헤더는 배포본에 포함하지 않습니다. 키가 없으면 임의로 생성해도 기존 장치와 일치하지 않습니다. USB 점검에는 키가 필요 없습니다.

## 코드 구조

- main.py에서 오프라인 변환 또는 읽기 전용 점검을 실행합니다.
- communication.py는 기존 import를 유지합니다. kkwak_comm/session.py의 Communication이 GUI 설정을 읽고 동기 전송을 관리합니다.
- kkwak_comm/core에서 명령 단위, 시간, 재연결 조건과 사전 검사를 다룹니다.
- kkwak_comm/usb에서 ACK 확인, USB 세션, 정지 후 복구를 다룹니다. 기립 및 복구에는 runtime이 전달하는 카메라 검증 함수가 필요합니다.
- kkwak_comm/wifi에서 UDP 서명, 응답 확인, 비동기 송수신, HTTP 클라이언트를 제공합니다.

Studio의 app/real_observer, app/control_clock.py, app/integration/real_robot.py, kkwak_core/command_contract.py를 이식했습니다. 다른 모듈의 core와 충돌하지 않도록 kkwak_comm 패키지로 묶었습니다. 실시간 runtime은 Studio의 USB, Wifi 또는 AsyncWifi 클래스를 직접 사용합니다. 별도의 동기 API는 arm에 명시적 승인, 로봇 ID와 카메라 만료시각 콜백이 필요하며 send_action에도 send_before가 필요합니다. 기존 Lite의 무조건적인 호출과 호환되지 않습니다. 동기 API의 기본 증분 제한은 3도이고 Studio runtime은 기기 지원 범위 안에서 기본 direct 모드를 사용합니다.

## 자동 테스트

```bash
cd 5_Communication
python -m unittest discover -s tests
```

가상 시리얼과 PC 내부 UDP 루프백을 사용합니다. 실물 전원, 장치 펌웨어와 구동 여부는 검증하지 않습니다.
