import json
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import vision_core as core
from vision import Vision


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.v = Vision(source="demo")

    def test_demo_matches_expected_cells_and_heading(self):
        _, data = self.v.demo(time.perf_counter)
        self.assertTrue(data["map_locked"] and data["map_valid"] and data["pose_valid"])
        pose = data["robot"]
        self.assertEqual((pose["row"], pose["col"]), (2, 1))
        self.assertAlmostEqual(pose["heading_deg_clockwise_from_up"], 0, delta=1)
        self.assertEqual(data["matrix"][0], [1, 2, 2, 4, 3])
        self.assertNotIn("collected_blue_cells", data)
        json.dumps(data, allow_nan=False)

    def test_no_old_pose_after_loss(self):
        _, data = self.v.demo(time.perf_counter)
        empty = core.make_demo_image(self.v.config, False)
        result = self.v.process(empty, time.perf_counter())
        self.assertFalse(result["pose_valid"])
        self.assertIsNone(result["robot"])
        self.assertTrue(result["map_valid"])
        data["matrix"][0][0] = -1
        self.assertEqual(self.v.reader.terrain[0][0], 1)

    def test_reset_drops_locked_map(self):
        img, data = self.v.demo(time.perf_counter)
        self.v.reset()
        fresh = self.v.process(img, time.perf_counter())
        self.assertFalse(fresh["map_valid"])
        self.assertGreater(fresh["map_version"], data["map_version"])
        with self.assertRaises(ValueError):
            self.v.process(img, fresh["capture_s"])

    def test_unlocked_mode(self):
        _, data = Vision(source="demo", lock_frames=0).demo(time.perf_counter)
        self.assertTrue(data["map_valid"])
        self.assertFalse(data["map_locked"])
