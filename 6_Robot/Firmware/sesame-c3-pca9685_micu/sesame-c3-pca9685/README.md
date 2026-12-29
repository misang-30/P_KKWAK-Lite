# 꽥꽥이 미쿠 버전 펌웨어 코드 안내

ESP32-C3가 웹이나 USB로 명령을 받아 PCA9685로 서보 모터 8개를 움직이고, 128×64 OLED에 표정을 표시합니다. 이 문서는 펌웨어 버전 `2026.12.14.1`의 소스 15개를 기준으로 작성했습니다.

처음 읽을 때는 `sesame-c3-pca9685.ino`의 `setup()`과 `loop()`부터 보세요. 동작을 바꾸려면 `movement-sequences.h`, 표정을 바꾸려면 `face-bitmaps.h`부터 보면 됩니다.

## 전진 버튼을 누르면 어떤 코드가 실행될까?

1. **화면에서 요청 보내기** — `captive-portal.h`의 웹 화면에서 전진을 선택하면 브라우저가 로봇에 `/cmd?go=forward` 요청을 보냅니다.
2. **명령 등록** — 메인 파일의 `handleCommandWeb()`이 요청을 읽고 `queueMotion()`으로 `currentCommand`를 바꿉니다. 이때 HTTP의 `OK`는 요청 처리 응답입니다. 동작 완료 여부는 알려 주지 않습니다.
3. **표정과 동작 선택** — `loop()`가 `forward`를 확인하고 `showMotionFace("walk")`와 `runWalkPose()`를 호출합니다.
4. **관절 각도 계산** — 걷기 순서에 따라 `setServoAngle()`이 호출됩니다. `gaitAdjust()`가 보폭과 발 들기 비율을 적용하고 채널별 각도 보정값인 `servoSubtrim`을 더합니다.
5. **모터에 신호 보내기** — `logicalAngleToUs()`가 각도를 펄스 폭(µs)으로 바꾸고 `writeServoPulse()`가 I²C로 PCA9685에 기록합니다.

## 파일별 역할

### 메인 프로그램과 화면

| 파일 | 담당하는 일 |
| --- | --- |
| `sesame-c3-pca9685.ino` | 부팅, 웹 요청과 시리얼 명령 처리, 동작 선택, OLED 갱신을 연결합니다. `processSerial()`은 USB 입력을 읽고 `stopMotion()`은 명령을 지운 뒤 서보 출력을 끕니다. |
| `captive-portal.h` | 로봇이 브라우저에 보내는 HTML, CSS, JavaScript입니다. 방향 버튼, 자세 선택, 모터별 조절, 설정창, Wi-Fi 검색 화면을 구현합니다. |
| `face-bitmaps.h` | OLED용 1비트 그림 6개와 표정 목록 `FACE_LIST`를 담습니다. 파일 하단의 `#define`이 동작 이름과 실제 그림을 연결합니다. |
| `firmware-version.h` | `KKWAK_FW_VERSION`을 정의합니다. 부팅 로그와 상태 API에서 현재 펌웨어를 구별할 때 씁니다. |

### 움직임과 서보 제어

| 파일 | 담당하는 일 |
| --- | --- |
| `movement-sequences.h` | 관절 이름을 채널 번호로 연결하고 동작별로 각도와 실행 순서를 정합니다. 전진은 `runWalkPose()`, 후진은 `runWalkBackward()`, 손 흔들기는 `runWavePose()`입니다. |
| `gait-tuning.h` | 걷거나 회전할 때 각도를 서기 자세 기준으로 조절합니다. `strideScale`은 전후 보폭, `turnScale`은 회전 폭, `liftScale`은 발을 드는 높이입니다. `gaitSave()`와 `gaitLoad()`가 설정을 내부 비휘발성 저장소(NVS)에 저장하고 읽습니다. |
| `servo-profile.h` | 180도와 270도 서보의 중심 펄스 폭, 각도별 변환 비율, 출력 한계를 정의합니다. 기본 모드는 180도이며 두 모드 모두 논리 각도를 10~170도로 제한합니다. |
| `servo-hardware.h` | `beginServos()`로 PCA9685를 초기화합니다. `trimUs`와 `reversed`로 채널별 펄스 폭과 방향을 보정하고, 한 채널 또는 8개 채널에 신호를 씁니다. `lastServoUs`에는 마지막으로 명령한 펄스 폭이 들어갑니다. 실제 관절 위치는 측정하지 않습니다. |

### Wi-Fi와 펌웨어 업데이트

| 파일 | 담당하는 일 |
| --- | --- |
| `hotspot-config.h` | 자동 접속할 핫스팟 목록, 우선 접속 대상, 송신 출력, DHCP 대기 시간의 기본값을 정의합니다. 고정 IP 대체 기능은 기본적으로 꺼져 있습니다. |
| `hotspot-autojoin.h` | 저장된 설정을 읽고 주변 네트워크를 검색해 접속과 재시도를 처리합니다. `updateHotspot()`이 진행 상태를 관리하고 `handleHotspot()`이 웹에서 설정을 조회하거나 저장합니다. |
| `ota-update.h` | Wi-Fi로 펌웨어를 교체합니다. `otaAuthorize()`가 업데이트 요청을 검증하고 `handleOtaUpload()`가 펌웨어를 기록합니다. 업데이트 중 모터 출력을 끄고 성공하면 재부팅합니다. |

### 외부 프로그램의 관절 직접 제어(Observer)

외부 프로그램이 서보 8개의 목표 각도를 한 번에 보내는 기능입니다. 일반 동작처럼 미리 작성된 걷기 순서를 거치지 않고 `observerApply()`에서 `writeServoBank()`로 전달합니다.

| 파일 | 담당하는 일 |
| --- | --- |
| `observer-guard.h` | 명령 형식, 제어 세션을 구분하는 토큰, 명령 순번과 유효 시간을 검사합니다. 직접 제어의 만료 시간은 220ms, 임시 유지 시간은 1,000ms입니다. |
| `observer-usb.h` | USB 시리얼의 `OBS1` 명령을 처리합니다. 제어 시작, 목표 각도 적용, 수신 확인, 정지와 통신 끊김 감시를 담당합니다. |
| `observer-wifi.h` | UDP 포트 42120으로 직접 제어 패킷을 받고 인증을 확인한 뒤 명령을 처리하고 응답합니다. |
| `observer-wifi-key.local.h` | 무선 직접 제어와 OTA 인증에 쓰는 비밀 키를 보관합니다. 소스나 압축 파일을 공개할 때 이 파일은 제외하세요. |

## 부팅과 반복 처리

- **부팅 시 한 번** — `setup()`은 시리얼(115200bps), I²C, PCA9685, OLED를 초기화하고 보행 설정을 불러옵니다. 로봇 자체의 비밀번호 없는 Wi-Fi 접속점(AP)을 열고 DNS와 웹 서버를 시작합니다.
- **일반 동작 중** — `loop()`는 USB와 무선 입력을 확인하고 웹 요청, 표정, 걷기 시간 제한, 현재 동작을 처리합니다. `pressingCheck()`는 동작 중 대기하는 동안에도 새 명령이나 정지 요청을 확인합니다.
- **직접 제어 중** — USB와 UDP 처리를 우선하고 일반 웹 요청과 OLED 갱신을 건너뜁니다. 명령이 만료되면 임시 자세 유지를 시도하고, 유지 시간이 끝나면 PWM 출력을 끕니다.

## 수정할 때 찾아볼 곳

### 특정 동작의 미쿠 표정만 바꾸기

현재 `walk`와 `dance`는 모두 `sparkle` 그림을 씁니다. 걷는 표정만 바꾸려면 `face-bitmaps.h` 하단에서 다음 한 줄을 찾아 바꿉니다.

```cpp
// 변경 전
#define epd_bitmap_walk epd_bitmap_sparkle

// 변경 후
#define epd_bitmap_walk epd_bitmap_shy
```

전진·후진·좌회전·우회전은 모두 `walk`를 사용하므로 네 방향에 함께 적용됩니다. 전진만 다르게 하려면 메인 파일의 `forward` 분기에서 `showMotionFace()`에 전달하는 이름을 바꾸세요.

대기 표정 `idle`과 눈 깜빡임 `idle_blink`의 모든 프레임은 현재 같은 `loading` 그림을 사용합니다. 깜빡임이 눈에 보이려면 일부 프레임에 다른 그림을 연결해야 합니다.

### 보폭과 모터 조정하기

| 구분 | 엉덩이 관절 | 발 관절 |
| --- | --- | --- |
| 관절 이름 | R1, R2, L1, L2 | R3, R4, L3, L4 |
| PCA9685 채널 | 0, 1, 2, 3 | 4, 5, 6, 7 |
| 웹의 숫자 모터 번호 | 1, 2, 3, 4 | 5, 6, 7, 8 |

- 보폭만 줄이려면 `strideScale`을 낮춥니다. 보행 비율의 범위는 20~100%이고 100%가 원래 동작입니다.
- 발을 내딛는 순서를 바꾸려면 `movement-sequences.h`에서 해당 동작 함수를 수정합니다.
- 한 관절만 반대로 움직이면 `servo-hardware.h`에서 해당 채널의 `reversed` 값을 확인합니다.

### 웹 요청과 담당 함수 찾기

| 요청 | 담당 함수와 결과 |
| --- | --- |
| `/` | `handleRoot()`가 조종 화면을 보냅니다. |
| `/cmd?pose=wave` | `handleCommandWeb()`이 손 흔들기를 등록합니다. |
| `/cmd?go=forward&ttl=800&speed=60` | 전진 명령에 800ms의 갱신 기한과 임시 속도 비율 60%를 적용합니다. 속도 값은 NVS에 저장되지 않습니다. |
| `/cmd?stop=1` | `observerHalt()`를 통해 동작을 중단하고 PWM 출력을 끕니다. |
| `/getSettings`, `/setSettings` | 동작 지연 시간, 보행 반복 횟수 등의 설정을 읽거나 변경합니다. |
| `/api/status`, `/api/command` | `handleGetStatus()`와 `handleApiCommand()`가 외부 프로그램의 상태 조회와 명령 요청을 처리합니다. |
| `/api/wifi/scan`, `/api/wifi/connect`, `/api/wifi/status` | 주변 Wi-Fi 검색, 접속 요청, 진행 상태 확인을 처리합니다. |
| `/api/hotspot` | GET으로 자동 접속 설정을 조회하고 POST로 저장합니다. |
| `/api/ota` | POST로 펌웨어 파일을 받습니다. |

**걷기 기한 만료와 정지의 차이** — 양수인 `ttl`을 지정하면 200~10,000ms 범위로 제한됩니다. 기한 안에 명령이 갱신되지 않으면 `checkGoWatch()`가 서기 자세를 예약합니다. `ttl`을 생략하면 이 감시가 켜지지 않습니다. `stop`은 서기 자세를 유지하는 대신 모터 출력을 끄도록 요청합니다.

## 부팅 로그로 문제 찾기

I²C는 SDA GPIO 4, SCL GPIO 5를 사용합니다. PCA9685의 주소는 `0x40`, OLED의 주소는 `0x3C`입니다.

| 시리얼 로그 | 의미 |
| --- | --- |
| `PCA READY; outputs OFF` | 서보 드라이버 초기화에 성공했고 시작 시 출력은 꺼져 있습니다. |
| `PCA ERROR; motion disabled` | 드라이버 초기화에 실패해 동작을 실행할 수 없습니다. PCA9685 연결과 주소를 확인하세요. |
| `OLED unavailable; continuing headless.` | 화면 초기화에 실패했습니다. 다른 기능은 계속 실행됩니다. |
| `WATCHDOG: go not renewed -> stand` | 걷기 명령 갱신 기한이 지나 서기 자세로 전환합니다. |
