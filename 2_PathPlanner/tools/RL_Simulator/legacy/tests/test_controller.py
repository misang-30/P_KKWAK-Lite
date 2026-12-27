import unittest

import numpy as np

from led_rl.controller_mlp import MotionControllerMLP


class ControllerTests(unittest.TestCase):
    def test_controller_learns_teacher(self):
        model = MotionControllerMLP(seed=1)
        result = model.train_synthetic(samples=1_000, epochs=80, batch_size=128)
        self.assertLess(result.final_mse, 0.03)
        linear, angular = model.predict((0.0, 0.0), 0.0, (1.0, 0.0))
        self.assertGreater(linear, 0.4)
        self.assertLess(abs(angular), 0.2)


if __name__ == "__main__":
    unittest.main()
