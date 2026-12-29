# KKWAK Lite 미쿠 펌웨어 설치 가이드

Arduino IDE에서 ESP32-C3 기반 Sesame 로봇에 미쿠 펌웨어를 USB로 올리는 절차다. 펌웨어 버전은 `2026.12.14.1`이다. 각 파일의 역할은 [미쿠 펌웨어 코드 안내](sesame-c3-pca9685_micu/sesame-c3-pca9685/README.md)를 참고한다.

> **업로드 전** 로봇의 서보 전원을 물리적으로 끄고 USB-C 데이터 케이블로 보드에만 전원을 공급한다. KKWAK GUI와 시리얼 모니터 등 COM 포트를 사용하는 프로그램을 종료한다.

## 1. Arduino IDE에서 보드와 라이브러리 설치

보드 관리자에서 **esp32 by Espressif Systems**를 설치하고 **ESP32C3 Dev Module**을 선택한다.

라이브러리 관리자에서 아래 이름을 검색한다. 의존성 설치 창이 뜨면 **모두 설치(Install All)**를 누르고 세 항목이 설치됐는지 확인한다. 이미 설치돼 있다면 별도 ZIP 다운로드는 필요 없다.

| 라이브러리 관리자 검색어 | FINAL의 PlatformIO 기준 버전 | 용도 |
| --- | --- | --- |
| Adafruit SSD1306 | 2.5.13 | OLED 화면 제어 |
| Adafruit GFX Library | 1.12.1 | 글자와 표정 그리기 |
| Adafruit BusIO | 1.17.0 | Adafruit 라이브러리의 통신 지원 |

표의 버전은 프로젝트의 빌드 설정을 참고한 값이다. Arduino IDE에서 이 조합의 컴파일은 아직 검증하지 않았다.

`WiFi`, `WiFiUdp`, `Wire`, `WebServer`, `DNSServer`, `ESPmDNS`, `Preferences`, `Update`는 ESP32 보드 패키지에 포함된다. PCA9685는 `servo-hardware.h`에서 I²C로 직접 제어하므로 별도 PWM 드라이버 라이브러리를 설치할 필요가 없다.

## 2. 스케치와 헤더 파일 준비

이 문서가 있는 폴더를 기준으로 스케치 위치는 다음과 같다.

~~~text
sesame-c3-pca9685_micu/
└── sesame-c3-pca9685/
    └── sesame-c3-pca9685.ino
~~~

1. 기본 헤더 파일은 이미 스케치 폴더에 있다. `servo-hardware.h`, `face-bitmaps.h`, `observer-wifi.h` 등이 `.ino` 옆에 있는지 확인한다.
2. 같은 폴더에서 `hotspot-config.h.example`을 복제해 복사본의 이름을 `hotspot-config.h`로 바꾼다. Windows 탐색기에서 파일 확장자를 표시해 끝에 `.example`이 남지 않았는지 확인한다. 기존 로컬 설정 파일이 있다면 보존한다.
3. **Wi-Fi Auto를 사용한다면** 아래 인증키 파일도 준비한 후 업로드한다.

### 기존 로봇의 Wi-Fi 페어링 유지

현재 작업 공간에서는 FINAL과 Lite의 PC용 키 파일이 일치한다. 기존 로봇에 사용한 FINAL의 다음 헤더를 `.ino` 옆에 같은 이름으로 복사한다.

~~~text
KKWAK_Studio_FINAL/KKWAK_Studio/firmware/src/sesame-c3-pca9685/observer-wifi-key.local.h
~~~

Lite의 PC용 키는 `KKWAK_Lite/5_Communication/.observer_secrets/wifi_key.hex`에 있다. 이 파일은 펌웨어 헤더와 형식이 다르므로 확장자만 바꾸면 안 된다. 다른 장비에서는 해당 로봇과 페어링된 헤더를 사용한다.

> 인증키 헤더가 없어도 컴파일이 될 수 있다. 이 경우 로봇 Wi-Fi에 연결되더라도 Auto의 인증된 UDP 제어가 작동하지 않을 수 있다. 키 파일과 개인 핫스팟 설정은 Git에 올리거나 공유하지 않는다.

## 3. USB 업로드

1. Arduino IDE에서 [sesame-c3-pca9685.ino](sesame-c3-pca9685_micu/sesame-c3-pca9685/sesame-c3-pca9685.ino)를 연다.
2. **도구** 메뉴에서 아래 설정을 확인한다. 포트는 케이블을 연결했을 때 새로 나타나는 장치로 선택한다.

   | 항목 | 설정 |
   | --- | --- |
   | Board | ESP32C3 Dev Module |
   | USB CDC On Boot | Enabled |
   | Flash Mode | DIO |
   | Partition Scheme | Default 4MB with SPIFFS (4MB 보드 기준) |
   | Upload Speed | 460800 |
   | Erase All Flash Before Sketch Upload | Disabled |
   | Port | 실제 로봇의 COM 포트 |

3. **확인(✓)** 버튼으로 먼저 컴파일한다. 오류가 없으면 서보 전원이 꺼진 상태에서 **업로드(→)** 를 누른다.
4. 업로드가 끝나면 필요에 따라 보드의 RESET 버튼을 누른다. 부팅 로그는 시리얼 모니터에서 **115200 baud**로 확인한다. 확인 후 모니터를 닫는다.

## 4. KKWAK Lite에서 통신 확인

서보 전원을 끈 상태로 먼저 장치 ID와 응답을 확인한다. **로봇 제어 → 통신 점검**은 주행을 시작하지 않는다.

- **USB**는 대시보드의 통신 설정에서 실제 COM 포트와 115200 baud를 저장한다.
- **Wi-Fi**는 PC를 `Sesame-XXXX`에 연결하고 기본 AP 주소 `192.168.4.1`, UDP 포트 `42120`을 저장한다. 로봇 ID에는 실제 SSID 끝의 네 자리를 입력한다. 예를 들어 `Sesame-2788`이면 `2788`이다.

| 증상 | 먼저 확인할 항목 |
| --- | --- |
| `Adafruit_SSD1306.h` 또는 `Adafruit_GFX.h`를 찾지 못함 | 1단계의 라이브러리 설치 상태 |
| `servo-hardware.h`, `face-bitmaps.h` 등을 찾지 못함 | 2단계의 헤더 파일 위치 |
| `hotspot-config.h`를 찾지 못함 | 복사본의 실제 파일명과 확장자 |
| COM 포트가 없거나 열리지 않음 | USB 데이터 케이블, 선택한 포트, 시리얼 모니터 점유 여부 |
| Wi-Fi는 연결되지만 통신 점검 실패 | 실제 로봇 ID, IP, UDP 포트, 페어링된 인증키 헤더 포함 여부 |
