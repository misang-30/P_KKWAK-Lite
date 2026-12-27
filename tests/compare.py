import sys, json, math
from pathlib import Path

sys.path[:0] = [str(Path.cwd()), str(Path.cwd() / "5_Communication")]
from runtime import control_loop as d
from runtime.settings import ACTOR, OBSERVER, PLANNER
import numpy as np
from types import SimpleNamespace

d.torch.set_num_threads(1)
o, a, p = d.load_control_models(
    SimpleNamespace(actor=ACTOR, observer=OBSERVER, planner=PLANNER)
)
result = []
for j in range(4):
    grid = np.rot90(
        np.array(
            json.loads(Path("2_PathPlanner/tests/sample_map.json").read_text())[
                "matrix"
            ]
        ),
        j,
    ).copy()
    pose = [
        0.28 * math.sin(j * math.pi / 2),
        -0.28 * math.cos(j * math.pi / 2),
        math.pi / 2 + j * math.pi / 2,
    ]
    t = d.RouteTracker(p, grid, pose, (0.14, 0.14))
    c = d.ObserverController(o, a, max_age_s=0.18)
    prev = d.NEUTRAL.copy()
    for i in range(12):
        now = 1 + i * 0.04
        pkt = d.PosePacket(
            now - 0.01, pose[0] + 0.001 * i, pose[1] + 0.002 * i, pose[2] + 0.004 * i
        )
        est, s, age = c.estimate(now, d.normalized(prev), pkt)
        action = c.policy(est, t.route, t.index, t.red)
        prev = d.limit_angles(action, prev, 0)
        result.append(
            [
                np.array(t.cells).tolist(),
                est.tolist(),
                s.tolist(),
                action.tolist(),
                prev.tolist(),
            ]
        )
expected = json.loads(Path(__file__).with_name("expected.json").read_text())
if len(expected) != len(result):
    raise AssertionError("Sample count changed")
for i, (actual, baseline) in enumerate(zip(result, expected)):
    for j, (a, b) in enumerate(zip(actual, baseline)):
        if j in (0, 4):
            np.testing.assert_array_equal(a, b)
        else:
            np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-5, err_msg=f"frame {i}")
print(f"PASS | {len(result)} frames | exact match = {result == expected}")
