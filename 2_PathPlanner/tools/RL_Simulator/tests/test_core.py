import unittest

import numpy as np

from led_rl.constants import Action, Cell
from led_rl.cv_adapter import VisionState
from led_rl.encoding import OBSERVATION_SIZE
from led_rl.env import LEDGridEnv,RewardConfig
from led_rl.grid_utils import astar_path, reachable
from led_rl.map_generator import MapGenerator


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.grid = np.array(
            [
                [2, 2, 2, 2, 3],
                [2, 1, 1, 2, 2],
                [2, 2, 2, 4, 2],
                [2, 1, 2, 2, 2],
                [2, 2, 2, 1, 2],
            ],
            dtype=np.int8,
        )

    def make_env(self, start=(2, 0), direction=0):
        env = LEDGridEnv(max_steps=40,reward_config=RewardConfig(shaping_weight=0))
        obs, _ = env.reset(
            options={"grid": self.grid, "robot_pos": start, "direction": direction}
        )
        return env, obs

    def test_observation_shape(self):
        _, obs = self.make_env()
        self.assertEqual(obs.shape, (OBSERVATION_SIZE,))
        self.assertEqual(float(obs[:25].sum()), 1.0)
        self.assertEqual(float(obs[25:50].sum()), 1.0)

    def test_out_of_bounds_reward_is_minus_20(self):
        env, _ = self.make_env(start=(0, 0))
        _, reward, terminated, truncated, info = env.step(Action.UP)
        self.assertEqual(reward, -20.0)
        self.assertEqual(info["position"], (0, 0))
        self.assertFalse(terminated)
        self.assertFalse(truncated)

    def test_revisit_reward_is_minus_2(self):
        env, _ = self.make_env(start=(2, 0))
        env.step(Action.DOWN)
        _, reward, *_ = env.step(Action.UP)
        self.assertEqual(reward, -2.0)

    def test_blue_reward_only_once(self):
        env, _ = self.make_env(start=(2, 2))
        _, reward, *_ = env.step(Action.RIGHT)
        self.assertEqual(reward, 80.0)
        self.assertEqual(int(env.grid[2, 3]), Cell.WHITE)

    def test_goal_reward(self):
        self.grid[self.grid==Cell.BLUE]=Cell.WHITE
        env, _ = self.make_env(start=(0, 3))
        _, reward, terminated, _, info = env.step(Action.RIGHT)
        self.assertEqual(reward, 200.0)
        self.assertTrue(terminated)
        self.assertEqual(info["event"], "goal")

    def test_red_collision(self):
        env, _ = self.make_env(start=(1, 0))
        _, reward, terminated, _, info = env.step(Action.RIGHT)
        self.assertEqual(reward, -100.0)
        self.assertTrue(terminated)
        self.assertEqual(info["event"], "red_collision")

    def test_action_mask_blocks_red_and_boundary(self):
        env, _ = self.make_env(start=(0, 0))
        mask = env.action_mask()
        self.assertFalse(mask[Action.UP])
        self.assertFalse(mask[Action.LEFT])
        self.assertTrue(mask[Action.RIGHT])


class MapTests(unittest.TestCase):
    def test_random_maps_are_reachable(self):
        generator = MapGenerator(seed=123)
        for _ in range(100):
            generated = generator.generate()
            self.assertTrue(reachable(generated.grid, generated.start, generated.goal))
            self.assertTrue(astar_path(generated.grid, generated.start, [generated.goal]))

    def test_cv_adapter(self):
        payload = {
            "grid": [
                [1, 2, 2, 4, 3],
                [1, 2, 1, 2, 2],
                [4, 2, 2, 2, 1],
                [2, 1, 2, 4, 2],
                [2, 2, 2, 1, 3],
            ],
            "robot": {"row": 2, "col": 1, "angle_deg": -1.5},
            "valid": True,
        }
        state = VisionState.from_dict(payload)
        self.assertEqual(state.observation().shape, (136,))


if __name__ == "__main__":
    unittest.main()
