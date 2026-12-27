"""맵 영역 검증과 미리보기 좌표 변환. GUI와 별도로 검증 가능."""
import cv2
import numpy as np


def validate_quad(points, min_area=2500):
    q = np.asarray(points, dtype=np.float32)
    if q.shape != (4, 2) or not np.isfinite(q).all():
        raise ValueError('맵의 좌상·우상·우하·좌하 4점을 지정하세요.')
    signed = float(cv2.contourArea(q, oriented=True))
    if not cv2.isContourConvex(q) or signed <= 0:
        raise ValueError('네 점을 좌상 → 우상 → 우하 → 좌하 순서로 지정하세요. 선이 교차하면 안 됩니다.')
    if signed < float(min_area):
        raise ValueError('선택한 맵 영역이 너무 작습니다. 실제 5×5 맵 전체를 선택하세요.')
    return q.copy()


def order_marker_ids(markers, ids):
    if len(ids) != 4 or len(set(ids)) != 4 or any(i not in markers for i in ids):
        raise ValueError('설정된 모서리 마커 4개를 모두 카메라에 보여주세요.')
    centers = np.asarray([markers[i].mean(axis=0) for i in ids], dtype=np.float32)
    center = centers.mean(axis=0)
    order = np.argsort(np.arctan2(centers[:, 1]-center[1], centers[:, 0]-center[0]))
    order = np.roll(order, -int(np.argmin(centers[order].sum(axis=1))))
    validate_quad(centers[order], min_area=1)
    return [int(ids[i]) for i in order]


def preview_to_frame(x, y, widget_size, display_size, frame_size):
    ww, wh = widget_size
    dw, dh = display_size
    fw, fh = frame_size
    if min(dw, dh, fw, fh) <= 0:
        return None
    px, py = x-(ww-dw)/2, y-(wh-dh)/2
    if not (0 <= px < dw and 0 <= py < dh):
        return None
    return (px*fw/dw, py*fh/dh)
