# 1. Vision | 픽셀에서 보드 좌표까지

[목차](0_System_Architecture.md) · [다음 장](2_PathPlanner_PPO.md)

카메라가 비스듬히 놓이면 같은 한 칸도 화면 위쪽과 아래쪽에서 크기가 다르다. Vision은 보드 평면을 기준으로 영상을 펴고, **고정된 지형**과 **계속 바뀌는 로봇 자세**를 분리해 기록한다.

## 한 프레임의 처리

1. [카메라 입력](../1_Vision/capture.py)에서 영상을 취득한다. 촬영 시각을 함께 보관해야 나중에 오래된 프레임을 구별할 수 있다.
2. [Vision 설정 예시](../1_Vision/config.example.json)에 맞춰 ArUco 마커를 찾는다. 기본 사전은 `DICT_4X4_50`이며 보드 기준 마커는 ID 0~3, 로봇은 ID 10이다. 각 ID가 설정된 실제 위치와 일치해야 한다.
3. 기준점 사이의 대응으로 호모그래피를 구한다. 이는 이미지의 점을 평면 지도 위의 점으로 옮기는 3×3 변환이다. 보드 밖에 인쇄한 마커의 위치와 실제 LED 중심 간격은 별도로 확인한다.
4. [vision_core.py](../1_Vision/vision_core.py)의 `cell_roi_bounds`가 칸 안쪽의 검사 영역을 정한다. `classify_color`는 BGR을 HSV로 바꿔 색상 범위에 들어온 픽셀을 센다. `MapReader.update`는 로봇이 가리는 칸을 피하고 최근 분류를 다수결로 보강한다.
5. 25칸을 확인하고 맵을 잠근다. 잠금 이후에도 로봇의 위치와 방향은 계속 갱신한다. 수집한 파란 칸 목록은 원본 지형과 구분한다.

| 값 | 의미 | 운용 시 확인 |
|---|---|---|
| −1 / 0 | 미확정 / 꺼짐 | 잠금 전 조명, 노출, 가림 확인 |
| 1 | 빨강 | 회피할 칸 |
| 2 | 흰색 | 일반 이동 칸 |
| 3 | 초록 | 목표 한 칸 |
| 4 | 파랑 | 수집할 칸 |

## GUI와 Runtime이 주고받는 값

루트 GUI가 내보내는 `1_Vision/output/observer_state.json`은 `kkwak-live-camera-v1` 형식이다. 파일명에서 Observer는 수신 측을 가리킨다. 38차원 상태는 이 파일을 읽은 뒤 계산한다. [독립 Vision API](../1_Vision/vision.py)의 `kkwak-vision-v1`과 스키마가 다르다.

| 필드 | 읽는 이유 |
|---|---|
| `capture_s`, `capture_qpc_s`, `capture_status` | 촬영 시각과 입력 상태 확인. 파일 수정 시각만으로 신선도를 판단하지 않는다. |
| `grid_shape`, `matrix`, `map_locked` | 5×5 지형과 잠금 확인 |
| `homography_status`, `board_cache` | 보드 변환을 계속 써도 되는지 검사 |
| `robot`, `tracking_quality` | 검출 여부, 보드 내부 여부, 위치와 방향 확인 |
| `collected_blue_cells` | 이미 수집된 좌표를 재계획에 반영 |

[geometry_valid](../2_PathPlanner/core/spatial_guard.py)와 [포즈 변환](../runtime/camera_packet.py)을 함께 읽는다. `fresh`, `manual`, `locked`, `cached_verified`의 조건을 확인한다. 보드나 카메라가 움직였다면 기존 변환을 그대로 사용하지 말고 기준점을 다시 맞춘다.

## 좌표를 손으로 계산해 보기

격자 인덱스는 `(행, 열)`, 연속 좌표는 `(x_cells, y_cells)` 순서다. 칸 중심은 열과 행에 각각 0.5를 더한다. 월드 좌표는 보드 중심이 원점이며 오른쪽이 +x, 위쪽이 +y다.

```text
x_m = (x_cells - 2.5) × pitch_x
y_m = (2.5 - y_cells) × pitch_y
yaw_rad = (90 - heading_deg_clockwise_from_up) × π / 180
```

[기본 설정](../config/runtime.json)에서 두 pitch는 0.14 m다. `(4, 2)`의 중심은 `(2.5, 4.5)`이고 월드 좌표는 `(0, −0.28) m`다. 화면 위쪽을 보는 0°는 월드 yaw +π/2, 오른쪽을 보는 90°는 0 rad이다.

**현장 점검** — 중심 칸에서 x와 y가 0에 가까운지, 오른쪽 한 칸에서 x만 약 0.14 m 증가하는지 확인한다. 방향만 틀리면 마커 부착 방향과 yaw 변환을 본다. 가장자리에서 오차가 커지면 렌즈 보정과 보드보다 높은 마커의 시차를 점검한다. 평면 변환만으로 높이 차가 사라지지는 않는다.
