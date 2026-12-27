"""Run the real shadow loop against a synthetic stationary pose, with no robot."""

import json
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from . import control_loop as d
from .settings import PLANNER
from kkwak_paths import PAIR, CONFIG
from .model_pair import verify_pair
from .system import ROOT


class Fixture:
    def __init__(self):
        self.index = 0
        self.grid = json.loads(
            (ROOT / "2_PathPlanner/tests/sample_map.json").read_text()
        )["matrix"]

    def read_record(self):
        self.index += 1
        return dict(
            schema="kkwak-live-camera-v1",
            frame_index=self.index,
            capture_s=time.monotonic(),
            capture_qpc_s=time.perf_counter(),
            grid_shape=[5, 5],
            matrix=self.grid,
            capture_status="ok",
            map_locked=True,
            homography_status="fresh",
            robot=dict(
                x_cells=2.5,
                y_cells=4.5,
                detected=True,
                inside_board=True,
                heading_deg_clockwise_from_up=0,
            ),
        )


def run():
    d.torch.set_num_threads(1)
    actor, observer = verify_pair(PAIR)
    fixture = Fixture()
    with tempfile.TemporaryDirectory() as directory:
        args = SimpleNamespace(
            actor=actor,
            observer=observer,
            planner=PLANNER,
            state=fixture,
            pitch_x=CONFIG["pitch_x"],
            pitch_y=CONFIG["pitch_y"],
            seconds=1.5,
            max_age=CONFIG["max_age"],
            period_ms=40,
            step_degrees=0,
            live=False,
            host=None,
            port=None,
            log=Path(directory) / "test.jsonl",
            raw_camera=False,
            relaxed_turns=False,
            auto_recover=False,
            auto_resume_camera=False,
            auto_resume_link=False,
            log_scene=True,
            goal_dance=False,
            recovery_timeout=45.0,
            max_recoveries=-1,
        )
        with (
            patch("socket.socket", side_effect=AssertionError("Unexpected socket")),
            patch(
                "kkwak_comm.usb.usb_session.open_usb",
                side_effect=AssertionError("Unexpected USB"),
            ),
        ):
            d.drive(args, device=None)
        records = [json.loads(line) for line in args.log.read_text().splitlines()]
        ticks = [row for row in records if row["kind"] == "tick"]
        if len(ticks) < 2 or any(
            len(row["requested_deg"]) != 8 or row["ack_s"] is not None for row in ticks
        ):
            raise RuntimeError("Invalid shadow telemetry")
        print(f"PASS | synthetic frames | {len(ticks)} ticks | 8 targets | no hardware")
