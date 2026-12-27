# Observer

카메라는 보드 위의 위치와 방향을 관측합니다. 관절과 발끝 상태는 직접 보이지 않습니다. Observer는 최근 관측과 이전에 적용한 정규화 명령으로 이 상태를 추정합니다.

- kkwak_observer/camera_observer.py의 CameraHistory가 12×15 입력 시퀀스를 만듭니다. Observer.estimate는 자세, 38개 상태값과 관측 나이를 반환합니다. 관측이 오래되면 상태 이력을 비웁니다.
- hybrid_observer.py와 mg90s_v6.py는 기준 물리 모델과 학습된 보정을 결합합니다. 물리 계수는 근사값입니다.
- pose_filter.py는 흔들리는 카메라 좌표를 평활화합니다.

루트에서 `python 3_Observer/main.py`를 실행하면 tests/sample.json을 읽고 이 모듈의 output/estimate.json에 기록합니다. valid가 false인 예시는 오래된 입력을 거부하는 경우입니다. 모델은 루트 공용 폴더에서 읽고 학습 시 연결된 Actor 해시를 확인합니다.
