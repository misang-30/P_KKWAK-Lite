# 4_MotionController — KKWAK

## 목적
PathPlanner의 경로와 Observer의 추정 상태를 받아 8개 서보의 연속 행동을 계산한다. 이 모듈은 오프라인 추론만 수행하며 ESP32에 명령을 전송하지 않는다.

## 구조
- `core/latent_control.py`: 원본 Studio 배포 참조 구현 그대로. D 모델을 지원한다. snapshot의 동명 파일은 구형 schema만 지원하므로 배포용으로 선택하지 않았다.
- `models/`: 원본 actor.pt 및 pair.json (D_joint 200M). Observer 모델은 3_Observer에서 사용하며 학습 스냅샷에도 보존한다.
- `main.py`: 새 독립 실행 어댑터. `tests/`: 합성 입력 및 단위 테스트.
- `training/`: 원본 Complete 패키지의 연구 코드, MuJoCo XML/STL, Warp 코드, 학습 가중치, 설정, Windows BAT, 원본 설명을 경로 그대로 보존. 학습은 Observer와 물리 환경을 필요로 하므로 완전 독립화하지 않았다. 큰 ZIP의 생성된 GPU 캐시는 포함하지 않는다.

## 설치 및 추론
Python 3.11 환경 예시 (CPU):
```powershell
conda create -n kkwak_motion python=3.11 -y
conda activate kkwak_motion
pip install -r requirements.txt
python main.py
python -m unittest discover -s tests -v
```
`python main.py --input tests/sample.json --output output/action.json`으로 경로 지정 가능. 예제는 합성 입력으로 실제 보행 성능을 의미하지 않는다.

## 입출력 계약
`history`: 시간순 4×38 Observer 상태 (최신 마지막). 실제 통합에서는 유효한 관측만 사용하고 시간 간격 40ms를 유지해야 한다. 초기 이력 채우기 및 관측 만료 시 정지는 통합 계층 책임이다.
`pose`: [x,y,yaw] (m,m,rad). `route`: [[x,y,heading],...] 같은 세계 좌표계, 현재 활성 waypoint부터 순서대로. `red`: 장애물 중심 [x,y] 목록. PathPlanner 격자 좌표를 실측 맵 좌표로 변환하는 작업은 통합 계층에서 수행한다.

출력 `raw_actor`: 원본 평균 행동 8개. `normalized_action`: [-1,1] 클리핑. `relative_offset_rad`: 중립 위치 대비 오프셋 (앞 4개 ±50°, 뒤 4개 ±48°). 실제 서보 절대각이나 PWM이 아니다. 순서는 R1,R2,L1,L2,R3,R4,L3,L4. 실제 기체에서는 중립각, 관절 제한, 방향, 충돌 방지, watchdog을 별도 적용해야 한다. 합성 출력으로 실물 구동 금지.

## 모델 이해
38차원 상태를 64차원 은닉층을 거쳐 24차원 평균 및 24차원 log variance로 인코딩한다. 최근 4개 상태의 posterior에 대해 현재와 과거의 거리 및 attention을 계산하여 memory 24차원을 얻는다. 경로 최대 4개 및 가까운 장애물 최대 4개를 8×8 토큰으로 구성한다. 토큰은 로봇 기준 전방/측방 거리(0.1m 정규화), 방향 sin/cos, 순서, 경로/장애물 표시, 유효 표시를 담는다. 4-head cross-attention으로 목표 특징 24차원을 만든다. D 모델은 현재 평균 24 + support로 가중한 memory 24 + 목표 24 = 72차원을 현재 상태 38과 결합하여 110차원 입력을 만든다. Actor 110→128→128→8 (Tanh 은닉층), Critic 110→128→1. 학습 시 Gaussian 행동을 샘플링하고 PPO로 갱신한다. 추론은 평균 행동을 사용한다. VAE 계열 재구성 함수는 원본에 존재하지만 모든 학습 단계에서 사용된다고 단정하지 않는다.

## 재학습
`training/README_KO.md`가 원본 상세 설명이다. Windows CMD에서 `cd training` 후 `01_SETUP.bat`, `02_CHECK.bat`, `03_SMOKE.bat`, `04_TRAIN.bat` 순서. 원본은 Python 3.12/CUDA 12.8 호환 드라이버를 요구한다. 기본 200M→210M 추가학습, 512 병렬 환경, rollout 16, minibatch 1024, 2 epoch, LR 2e-5. 메모리가 부족하면 첫 본학습 전 `04_TRAIN.bat --worlds 128` 등으로 조정. `05_BASELINE.bat`, `06_STATUS.bat`, `07_EXPORT.bat`는 평가/상태/내보내기. 원본 학습은 경로 근접도, 진행량, 후진, 횡방향 진동, 회전점 접근 등 보상을 사용한다. GPU 실행과 성능 개선은 이번 작업에서 검증하지 않았다.

## 검증 및 한계
CPU 원본 체크포인트 로딩, 해시 일치, 합성 입력 추론, 결정적 반복, 잘못된 입력 거부를 검사했다. 실제 Observer 연속 데이터, 경로 좌표 변환, Windows, CUDA, MuJoCo/Warp 학습, 실물 보행은 미검증. 원본의 200M 모델이며 255.2M 모델이라고 주장하지 않는다. 배포 전 원본 코드 및 모델 공개 권한 확인 필요.
