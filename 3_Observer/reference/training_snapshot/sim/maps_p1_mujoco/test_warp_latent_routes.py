import unittest

import numpy as np
import torch
import warp as wp

from .latent_control import scene_tokens
from .train_latent_routes import tangent_targets
from .warp_latent_routes import WarpRoutes, batched_tokens, _measure_feet


class WarpRouteTests(unittest.TestCase):
    def test_history_token_contract_and_padding_match_cpu(self):
        torch.set_num_threads(1)
        route = np.array([[0., 0.], [.14, 0.], [.14, .14], [0., 0.]])
        red = np.array([[.28, .14], [.28, 0.], [.14, -.14], [0., 0.]])
        pose = np.array([.03, .012, -.70])
        tensor = lambda x: torch.as_tensor(x, dtype=torch.float32)
        for index in (1, 2):
            expected = scene_tokens(pose, tangent_targets(pose, route[:3], index), red[:3])
            actual = batched_tokens(tensor([pose[:2].tolist()]), tensor([pose[2]]),
                                    tensor(route[None]), torch.tensor([3]), torch.tensor([index]),
                                    tensor(red[None]), torch.tensor([3]))[0]
            np.testing.assert_allclose(actual.numpy(), expected, atol=1e-6)

    def test_warp_measures_red_foot_contact_and_resets_only_selected_world(self):
        world = WarpRoutes(2, "cpu", 17, use_graph=False)
        other_position = world.qpos[1].clone()
        other_route = world.route[1].clone()
        world.reset(torch.tensor([True, False]))
        torch.testing.assert_close(world.qpos[1], other_position)
        torch.testing.assert_close(world.route[1], other_route)
        # A randomized layout does not start at (0, 0). Also, ctrl is
        # torque in V6, not a joint-angle target. Hold the measured angles.
        world.red.zero_()
        world.red_count.zero_()
        world.warp_targets.copy_(world.qpos[:, world.joint_qpos])
        world.warp_touches.zero_()
        for _ in range(4):
            world._physics_chunk()
        wp.synchronize_device(world.wp_device)
        self.assertGreater(world.warp_flags[0].sum().item(), 0)
        self.assertEqual(world.warp_touches.tolist(), [0, 0])
        self.assertEqual(world.capacity_failures(), 0)

        # Freeze the actual last physics contact snapshot. Independently
        # identify a floor/foot contact of world 0 using the geometry lookup.
        # A red region is virtual (not a physical geom), so changing its
        # location is a valid controlled test without taking a physics step.
        contact = world.data.contact
        n = int(wp.to_torch(world.data.nacon)[0].item())
        geoms = wp.to_torch(contact.geom)[:n].numpy()
        ids = wp.to_torch(contact.worldid)[:n].numpy()
        positions = wp.to_torch(contact.pos)[:n].numpy()
        lookup = wp.to_torch(world.foot_lookup).numpy()
        foot_points = [pos[:2].copy() for (g0, g1), w, pos in
                       zip(geoms, ids, positions)
                       if w == 0 and ((g0 == world.floor and 0 <= g1 < len(lookup)
                                       and lookup[g1] >= 0) or
                                      (g1 == world.floor and 0 <= g0 < len(lookup)
                                       and lookup[g0] >= 0))]
        self.assertTrue(foot_points, "No actual world-0 floor/foot contact")

        def measure():
            world.flags.zero_()
            world.touches.zero_()
            wp.launch(_measure_feet, contact.geom.shape[0],
                      [world.data.nacon, contact.geom, contact.worldid, contact.pos,
                       world.foot_lookup, world.floor, world.warp_red,
                       world.warp_red_count, world.flags, world.touches],
                      device=world.wp_device)
            wp.synchronize_device(world.wp_device)
            return world.warp_touches.tolist()

        # Negative control: one tile far from every actual contact.
        far = np.max(np.abs(positions[:, :2]), axis=0) + 1.0
        world.red[0, 0].copy_(torch.from_numpy(far))
        world.red_count.copy_(torch.tensor([1, 0], dtype=torch.int32))
        self.assertEqual(measure(), [0, 0])
        # Positive control: the tile contains an independently observed foot
        # contact. World 1 still has no red tiles and must remain untouched.
        world.red[0, 0].copy_(torch.from_numpy(foot_points[0]))
        self.assertEqual(measure(), [1, 0])
        self.assertGreater(world.warp_flags[0].sum().item(), 0)
        # Disable the tile again, proving that contact alone is insufficient.
        world.red_count.zero_()
        self.assertEqual(measure(), [0, 0])

    def test_red_contact_kernel_boundaries_and_world_isolation(self):
        wp.init()
        device = wp.get_device("cpu")
        # floor=0, foot=1, non-foot=2. Last record is beyond nacon.
        geom = wp.array(np.array([[0, 1], [1, 0], [0, 2], [0, 1]], np.int32),
                        dtype=wp.vec2i, device=device)
        ids = wp.array([0, 1, 1, 1], dtype=int, device=device)
        pos = wp.array(np.array([[.07, 0, 0], [.071, 0, 0], [0, 0, 0], [0, 0, 0]], np.float32),
                       dtype=wp.vec3, device=device)
        n = wp.array([3], dtype=int, device=device)
        lookup = wp.array([-1, 0, -1], dtype=int, device=device)
        red_t = torch.zeros((2, 1, 2), dtype=torch.float32)
        count_t = torch.ones(2, dtype=torch.int32)
        red = wp.from_torch(red_t, dtype=wp.vec2)
        count = wp.from_torch(count_t)
        flags = wp.zeros((2, 4), dtype=int, device=device)
        touches = wp.zeros(2, dtype=int, device=device)

        def measure():
            flags.zero_()
            touches.zero_()
            wp.launch(_measure_feet, 4, [n, geom, ids, pos, lookup, 0,
                                        red, count, flags, touches], device=device)
            wp.synchronize_device(device)
            self.assertEqual(wp.to_torch(flags).tolist(), [[1, 0, 0, 0], [1, 0, 0, 0]])
            return wp.to_torch(touches).tolist()

        self.assertEqual(measure(), [1, 0])  # inclusive edge; outside, non-foot and padding rejected
        red_t[1, 0, 0] = .071
        count_t[0] = 0
        self.assertEqual(measure(), [0, 1])  # reverse geom order and world isolation
        count_t.zero_()
        self.assertEqual(measure(), [0, 0])
