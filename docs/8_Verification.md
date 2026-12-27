# 8. 검증 기록 | KKWAK Lite(4)

[목차](0_System_Architecture.md) · [실행 흐름](7_Runtime_Flow.md)

**판정** — Windows 사용자 실행 기록과 Linux 검증 기록에서 각각 96개 테스트가 통과했다. 합성 입력 48개에 대한 회귀 비교에서도 두 환경 모두 경로와 정수 목표 각도가 기준과 일치했다. 실물 보행 성능은 이 결과로 평가할 수 없다.

## 1. 검증 결과

| 항목 | Windows | Linux |
|---|---|---|
| 모듈 및 루트 테스트 | 96개 통과 | 96개 통과 |
| `python tests/compare.py` | PASS, 48프레임, exact match = False | PASS, 48프레임, exact match = True |
| `python main.py --test` | 9주기, 목표 8개, 장치 전송 없음 | 21주기, 목표 8개, 장치 전송 없음 |
| GUI | 사용자 데모 실행 확인 | 가상 디스플레이에서 합성 입력 Shadow 시작·표시·중단 확인 |

Windows 결과는 제공된 콘솔 기록과 실행 확인에 근거한다. Linux 기존 검증 환경은 Python 3.12, CPU PyTorch 2.8.0, NumPy 2.3.5, OpenCV 5.1.0이다. 주기 횟수는 해당 실행 사례이며 처리 속도의 보장값이 아니다.

Windows `--simulate`의 예제 맵에서 `safe=true`, `mission_complete=true`, `score=276.61`, `hardware_sent=false`, 변환 결과 `sent=false`를 확인했다. 이 점수는 한 맵에서 가상 경로를 평가한 값이다. 실제 로봇이 파란 칸을 모두 밟아 완주했다는 뜻은 아니다.

## 2. exact match가 False인데 왜 통과했나?

[비교 스크립트](../tests/compare.py)는 Lite(3)의 255.2M 실행 경로로 만든 [기준 출력](../tests/expected.json)을 사용한다. 예제 맵을 0°, 90°, 180°, 270°로 회전하고 각 방향에 12개의 합성 자세를 적용한다. 기존 Studio 전체 기능과의 비교는 범위에 포함하지 않는다.

| 비교 대상 | 통과 기준 |
|---|---|
| 계획 경로, 마지막 8개 정수 각도 | 모든 원소가 정확히 일치 |
| 추정 자세, 38개 상태, 정규화 행동 | 각 값의 절대 오차가 `0.00001 + 0.00001 × abs(기준값)` 이하 |

검사를 모두 통과한 뒤 전체 목록이 완전히 같은지를 별도로 출력한다. Windows의 False는 부동소수점 값 일부가 허용 범위 안에서 달랐다는 뜻이다. 예를 들어 0.2와 0.200001은 다르지만 비교를 통과한다. 정수 각도가 1°라도 다르면 검사가 실패한다.

## 3. 재현 순서

[설치 안내](../README.md)에 따라 환경을 준비한다. 아래 명령은 프로젝트 루트에서 시작한다. GUI 테스트에는 데스크톱 화면이 필요하다.

```bash
python main.py --test
python tests/compare.py
python main.py --simulate
python main.py --demo
```

데모 창을 닫은 다음 전체 테스트를 실행한다. 아래 반복문은 Windows Git Bash/UCRT64 또는 Linux Bash에서 사용할 수 있다. 괄호 안에서만 폴더를 옮기므로 원래 작업 폴더가 유지된다.

```bash
for module in 0_GUI 1_Vision 2_PathPlanner 3_Observer 4_MotionController 5_Communication .; do
  echo "$module"
  (cd "$module" && python -m unittest discover -s tests) || break
done
```

| GUI | Vision | PathPlanner | Observer | MotionController | Communication | 루트 | 합계 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 26 | 26 | 3 | 4 | 3 | 31 | 3 | 96 |

테스트 수와 마지막 `OK`를 각 폴더에서 확인한다. 루트에서 discover를 한 번만 실행하면 루트 테스트 3개만 확인할 수 있다.

- [selftest.py](../runtime/selftest.py)는 USB와 소켓 접근을 차단한다. 두 주기 이상 기록되고 각 주기에 목표 8개와 빈 ACK가 있어야 통과한다.
- [system.py](../runtime/system.py)는 모듈별 프로그램을 실행해 JSON으로 결과를 넘긴다. 기본 결과는 `output/runtime_report.json`이다. 같은 위치에 유지되는 합성 입력은 보행 물리 검증에 쓰지 않는다.
- [PPO 실습](2_PathPlanner_PPO.md)의 CPU 환경 2개, 8스텝, 업데이트 1회에서 전이 16개와 결과 파일 4개 생성을 확인했다. 완료된 에피소드는 0개였다. 학습 수렴 여부는 평가하지 않았다.
- [각도 변환 실습](4_MotionController.md)의 Linux 기본 예제에서 `[142, 51, 33, 145, 170, 18, 32, 170]`과 `sent=false`를 확인했다.

## 4. 실제 장비 시험 기록 양식

아래 표는 제공된 기록에서 결과를 확인하지 못한 항목이다. 시험한 날짜, 코드 커밋, 펌웨어 버전, 모델 이름, 장비와 로그 파일명을 함께 남긴다. 공개 로그에는 접속 키나 개인 경로를 포함하지 않는다.

| 항목 | 남길 관측값 | 상태 |
|---|---|---|
| 실제 보드와 카메라 | 25칸 판독 오류, 중앙·모서리 위치 오차, 마커 누락률 | 미확인 |
| 실제 Shadow | 주기 분포, 최대 관측 나이, 추적 손실 시 반응 | 미확인 |
| USB와 Wi-Fi 각각 | 장치 식별, 응답 지연, 누락·재시도, 정지 응답 | 미확인 |
| 펌웨어 빌드 및 장치 설정 | 보드 버전, 드라이버 초기화, 채널·반전·기립 설정 | 미확인 |
| 실물 안전과 보행 | 전원 차단, 기구 간섭, 경유점 통과, 파랑 수집과 완주 | 미확인 |

[하드웨어 확인 사항](6_Robot_Hardware.md)을 먼저 검토한다. 실제 구동 검증이 끝나기 전에는 장시간 25 Hz 유지, 긴급 정지 성능, 실물 완주율을 검증 완료로 표기하지 않는다.
