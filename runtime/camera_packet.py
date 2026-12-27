import math
from kkwak_observer.camera_observer import PosePacket

def cvgame_packet(state, capture_s, pitch_x_m, pitch_y_m, *, allow_edge=False):
    from .planner import geometry_valid
    if state.get("grid_shape") != [5, 5]:
        raise ValueError("Expected CVGame 5x5 continuous board coordinates.")
    if state.get("capture_status", "ok") != "ok" or not state.get("map_locked"):
        return None
    if not geometry_valid(state):
        return None
    robot = state.get("robot")
    if not robot or not robot.get("detected") or (not robot.get("inside_board") and not allow_edge):
        return None
    return PosePacket(
        capture_s,
        (float(robot["x_cells"])-2.5)*pitch_x_m,
        (2.5-float(robot["y_cells"]))*pitch_y_m,
        math.radians(90.-float(robot["heading_deg_clockwise_from_up"])),
    )


