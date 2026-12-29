# KKWAK Lite 설치 및 실행

Windows 64비트와 Miniconda를 기준으로 설명합니다. Python 3.12와 CPU용 PyTorch로 실행할 수 있습니다. 설치 확인에는 카메라나 로봇이 필요 없습니다.

## 1. 저장소 준비

GitHub에서 **Code → HTTPS** 주소를 복사합니다. Anaconda PowerShell Prompt에서 아래 주소를 실제 저장소 주소로 바꿔 실행합니다. 이미 내려받았다면 `main.py`와 `env`가 있는 폴더로 이동합니다.

```powershell
git clone <저장소-HTTPS-주소> KKWAK_Lite
cd KKWAK_Lite
```

## 2. Python 환경 설치

처음 한 번만 [Windows용 환경 파일](env/environment.yml)로 환경을 만듭니다. Conda가 Python과 pip 패키지를 함께 설치합니다.

```powershell
conda env create -f env/environment.yml
conda activate kkwak_lite
python -m pip check
python main.py --test
```

`PASS`와 `8 targets`가 나오면 합성 카메라 입력으로 8개 관절 목표값을 계산한 것입니다. 이 검사는 로봇을 움직이지 않습니다.

**버전을 찾을 수 없는 경우** 새 환경에서 [최소 요구 버전](requirements.txt)으로 설치할 수 있습니다. 이 경우 패키지 버전이 달라질 수 있습니다.

```powershell
conda create -n kkwak_lite_alt python=3.12 pip tk -y
conda activate kkwak_lite_alt
python -m pip install -r requirements.txt
python main.py --test
```

## 3. GUI 실행

새 터미널을 열 때마다 저장소 최상위 폴더에서 설치한 환경을 활성화합니다. 대체 환경을 만들었다면 환경 이름을 `kkwak_lite_alt`로 바꿉니다.

```powershell
conda activate kkwak_lite
python main.py
```

카메라 없이 화면만 확인할 때는 `python main.py --demo`를 사용합니다. 별도의 Vision 프로세스를 실행할 필요가 없습니다.

## 보행 모델 선택

**로봇 제어 → 보행 모델**에서 선택합니다. 실행 중에는 선택이 잠기며, GUI를 다시 열면 기본값으로 돌아갑니다.

| 표시 | 학습 스텝 | 모델 폴더 |
|---|---:|---|
| 2억 | 200,000,000 | [D_joint](training/JointTraining/reference/) |
| 2억 5,520만 (기본값) | 255,200,000 | [D_joint_path](models/D_joint_path_255200000/) |

선택한 모델은 **Shadow 20초**, **5초 시험**, **Auto · 목표까지**에 적용됩니다. 실행 전에 같은 폴더의 `actor.pt`와 `observer.pt`가 `pair.json`에 기록된 해시와 일치하는지 확인합니다. 세 파일을 함께 유지하세요.

**Manual · 방향키**와 **Auto · 방향키**는 펌웨어의 보행 명령을 사용합니다. 두 모드와 통신 점검은 보행 모델 선택의 영향을 받지 않습니다.

두 모델을 비교할 때는 같은 맵과 시작 위치, 방향을 유지하고 각각 Shadow를 먼저 실행하세요. Shadow에서는 계산 결과만 확인합니다. 실제 이동 성능은 별도의 실물 시험에서 확인해야 합니다.

## 4. 카메라와 로봇 연결

1. 로봇을 보드에서 치우고 **대시보드 → 카메라 연결**을 누릅니다. 보드 모서리 마커와 25칸이 모두 보이게 맞춥니다.
2. **맵 읽기**를 누르고 초록 목표가 정확히 한 칸인지 확인합니다. **맵 잠금** 후 로봇을 놓고 ID 10 마커의 위치와 방향을 확인합니다. 한 칸의 실제 가로·세로 간격이 14cm와 다르면 [실행 설정](config/runtime.json)의 `pitch_x`, `pitch_y`를 미터 단위로 수정하고 다시 실행합니다.
3. **통신 설정**에서 아래 연결 방법 중 하나를 선택하고 저장합니다.
4. **로봇 제어**에서 로봇의 4자리 16진수 ID를 입력합니다. 카메라 마커 번호와 별개입니다. **통신 점검**으로 응답을 확인합니다.

| 연결 | 준비 사항 |
|---|---|
| USB | 데이터 케이블로 연결하고 장치 관리자에 표시된 COM 포트와 115200 baud를 선택합니다. Arduino 시리얼 모니터는 닫습니다. |
| Wi-Fi | 로봇과 같은 네트워크에 연결합니다. 로봇 AP 기본 주소는 `192.168.4.1`, UDP 포트는 `42120`입니다. [페어링 키 설정](5_Communication/README.md#wi-fi-인증키)이 필요합니다. |

새 보드에는 [펌웨어 설치 가이드](6_Robot/Firmware/Readme.md)를 따라 업로드합니다. ESP32-C3의 **USB CDC On Boot**는 **Enabled**로 설정합니다. USB 통신 점검에는 Wi-Fi 키가 필요 없습니다.

## 5. 실물 시험

**전원 차단 스위치를 손이 닿는 곳에 두고 로봇 주위를 비우세요.** 서보 순서와 방향, 기구 간섭, 카메라 보정을 먼저 확인합니다. [GUI 조작 방법](0_GUI/README.md)을 참고하세요.

1. **Shadow 20초**에서 카메라 추적과 경로를 확인합니다.
2. **5초 시험**에서 모델 이름과 로봇 ID를 확인하고 준비된 경우에만 `MOVE`를 입력합니다. 승인 직후 기립할 수 있고 준비·정지 시간은 5초에 포함되지 않습니다.
3. **Auto · 목표까지**는 시간 제한 없이 동작합니다. Wi-Fi 전용 **Auto · 방향키**는 최대 180초 동안 짧은 이동과 정지를 반복합니다. 주행 중 계속 감독하고, 정지 요청 후에도 정지가 확인되지 않으면 서보 전원을 차단합니다.

## 문제 해결

| 증상 | 확인할 항목 |
|---|---|
| `No module named torch` 또는 `serial` | `python -c "import sys; print(sys.executable)"`로 환경을 확인합니다. IDE에서도 같은 Python을 선택합니다. `serial`은 `pyserial` 패키지가 제공합니다. |
| USB 쓰기 시간 초과 | 포트와 케이블을 확인합니다. USB CDC 설정을 변경했다면 펌웨어를 다시 업로드합니다. |
| 웹 제어는 되지만 Wi-Fi 점검 실패 | 로봇 ID, PC와 펌웨어의 페어링 키, UDP 42120 연결을 확인합니다. |
| 목표 개수 오류 | 로봇을 치우고 **맵 초기화 → 맵 읽기 → 맵 잠금** 순서로 진행합니다. |
| 모델 누락 또는 해시 불일치 | 선택한 모델 폴더의 세 파일을 같은 Git 버전에서 복원합니다. |

## Git에 올릴 때

환경 파일과 두 모델 폴더를 포함하세요. 로컬 페어링 키, `.observer_secrets/`, `*.local.h`, `hotspot-config.h`, 개인 카메라 설정과 실행 로그는 공유하지 마세요. 커밋 전에 `git status --short`와 `git diff --cached --stat`으로 대상 파일을 확인하세요.
