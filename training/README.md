# 학습 자료

- [PathPlanner](PathPlanner/README.md)는 복구한 교육용 PPO 학습기와 시각화 도구입니다. 배포 모델을 생성한 정확한 훈련 절차는 확인되지 않았습니다. 실행용 NPZ는 자동으로 덮어쓰지 않습니다.
- [JointTraining](JointTraining/README_KO.md)은 기존 4_MotionController에 들어 있던 200M 기반 추가학습 프로젝트입니다. 실험을 위해 과거 모델과 자체 스냅샷을 보존했습니다. 런타임은 이 폴더를 import하지 않습니다. Windows와 별도 CUDA 환경을 전제로 하며 이번 검증에는 포함하지 않았습니다.
- 과거 중복 reference, 구형 시뮬레이터 조각, 개인 실험 runs는 원본 ZIP에서 보관하세요. 새 코드에 학습 결과를 반영할 때는 일치하는 쌍과 두 해시를 함께 관리합니다.
