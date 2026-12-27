

## 0_GUI
- 카메라 영상과 현재 상태 그외의 사용자 이벤트를 출력하고 읽는다.

| 표시 영역 | 표시 정보 |
|---|---|
| Camera | 원본 영상 및 ArUco 검출 |
| Bird's-eye View | 원근 보정 영상 |
| Map | 5×5 맵, 로봇 위치 및 방향 |
| Path | 계획된 경로 및 다음 경유점 |
| Observer | 추정 위치 및 방향 |
| Controller | 8개 서보모터 명령 |
| Communication | 연결 상태 및 통신 지연 |
| System | FPS, 제어 주기, 오류 상태 |

## 1_Vision
- 캘리브레이션
- 호모그래피
- 비전부에서 다음 구간으로 전달해야하는 기능
    - 로봇의 현재위치 
    - 로봇의 방향
    - 맵의 상태 

## 2_PathPlanner
- 현재 로봇의 위치와 맵의 상태를 토대로 경로 계획

## 3_Observer
- 현재 로봇의 상태 추정

## 4_Control Planner 
- 어떻게 경로를 갈 것인지 제어 계획

## 5_Communication
- 로봇에 통신으로 정보전달

## 6_Robot
- 꽉꽉이 로봇
