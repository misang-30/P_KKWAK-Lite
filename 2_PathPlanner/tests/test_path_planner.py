import json
import unittest
from path_planner import PathPlanner, ROOT

class TestPlanner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.planner = PathPlanner()

    def test_sample(self):
        d = json.loads((ROOT/'tests/sample_map.json').read_text())
        r = self.planner.plan(d['matrix'], d['start'], d['direction'])
        self.assertTrue(r['safe'])
        self.assertTrue(r['mission_complete'])
        self.assertEqual(r['path'][0], d['start'])

    def test_early_goal(self):
        grid = [[3,2,2,2,2],[2,1,1,1,1],[1,1,4,2,2],[2,2,2,2,2],[2,2,2,2,2]]
        r = self.planner.plan(grid, [0,1], 3)
        self.assertTrue(r['safe'])
        self.assertFalse(r['mission_complete'])

    def test_invalid_map(self):
        with self.assertRaises(ValueError):
            self.planner.plan([[0]], [0,0])
