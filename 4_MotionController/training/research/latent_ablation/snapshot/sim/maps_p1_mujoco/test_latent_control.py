from unittest import TestCase
from unittest.mock import patch

import numpy as np
import torch

from .latent_control import DirectPlant, DT, HISTORY, LATENT, LatentPolicy, OBS, scene_tokens


class LatentTests(TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        self.policy = LatentPolicy().eval()
        self.history = torch.randn(1, HISTORY, OBS)
        self.scene = torch.tensor(scene_tokens([0., 0., 0.], [[.1, 0, 0.]])[None])

    def test_goal_routes_only_through_context_and_preserves_posterior(self):
        other = torch.tensor(scene_tokens([0., 0., 0.], [[-.1, 0, 0.]])[None])
        context, mu, var, _, _, _ = self.policy.encode(self.history, self.scene)
        other_context, other_mu, other_var, _, _, _ = self.policy.encode(self.history, other)
        self.assertEqual(tuple(context.shape), (1, LATENT))
        torch.testing.assert_close(mu, other_mu)
        torch.testing.assert_close(var, other_var)
        self.assertGreater(float((context - other_context).detach().norm()), 1e-5)
        first, _, _ = self.policy(self.history, self.scene, context)
        second, _, _ = self.policy(self.history, other, context)
        torch.testing.assert_close(first, second)
        self.assertEqual(tuple(first.shape), (1, 8))

    def test_attention_masks_padding_and_normalizes(self):
        corrupted = self.scene.clone()
        corrupted[:, 1:, :-1] = 300
        original, _, _, memory_weights, scene_weights, support = self.policy.encode(
            self.history, self.scene
        )
        alternative = self.policy.encode(self.history, corrupted)[0]
        torch.testing.assert_close(original, alternative)
        torch.testing.assert_close(memory_weights.sum(dim=-1), torch.ones(1))
        torch.testing.assert_close(scene_weights.sum(dim=-1), torch.ones(1))
        self.assertTrue((scene_weights[0, 1:] == 0).all())
        self.assertTrue(((support > 0) & (support <= 1)).all())

    def test_route_context_preserves_primary_and_conditions_on_red(self):
        policy = LatentPolicy(context_fraction=.24).eval()
        obstructed = torch.tensor(
            scene_tokens([0., 0., 0.], [[.1, 0, 0.]], [[.14, .14]])[None]
        )
        clear = policy.encode(self.history, self.scene)[0]
        context, _, _, _, weights, _ = policy.encode(self.history, obstructed)
        self.assertGreaterEqual(weights[0, 0].item(), .76)
        self.assertGreater(weights[0, 4].item(), 0.)
        torch.testing.assert_close(weights.sum(dim=-1), torch.ones(1))
        self.assertGreater((context - clear).norm().item(), 1e-5)
        policy.context_fraction = 0.
        torch.testing.assert_close(policy.encode(self.history, obstructed)[0], clear)

    def test_direct_targets_obey_limits_without_firmware_motion(self):
        plant = DirectPlant()
        plant.reset_direct()
        start = plant.data.ctrl.copy()
        with (
            patch.object(plant.sim, "command", side_effect=AssertionError("firmware gait called")),
            patch.object(plant.sim, "step", side_effect=AssertionError("firmware stepping called")),
        ):
            plant.direct_step(np.array([1., -1.] * 4))
        self.assertGreater(np.linalg.norm(plant.data.ctrl - start), .04)
        self.assertTrue((np.abs(plant.data.ctrl - start) <= 8.7 * DT + 1e-8).all())
        self.assertTrue((plant.data.ctrl >= plant.q_min - 1e-8).all())
        self.assertTrue((plant.data.ctrl <= plant.q_max + 1e-8).all())
        self.assertEqual(np.array(plant.sensor_history).shape, (HISTORY, OBS))
        with self.assertRaises(ValueError):
            plant.direct_step(np.full(8, np.nan))
