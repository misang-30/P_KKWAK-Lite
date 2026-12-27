import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import itertools, unittest
import numpy as np
import vision_core as gui
from homography import BoardTracker

class MarkerCacheTests(unittest.TestCase):
    def setUp(self):
        self.config=gui.read_config(None)
        self.detector=gui.MarkerDetector(self.config['aruco_dictionary'])
        self.markers=self.detector.detect(gui.make_demo_image(self.config,True))
        self.ids=list(self.config['board_marker_ids'])
        self.assertTrue(all(i in self.markers for i in self.ids))
    def test_all_sixteen_visibility_patterns(self):
        for bits in itertools.product((0,1),repeat=4):
            with self.subTest(bits=bits):
                board=BoardTracker(self.config);initial=board.update(self.markers).copy()
                visible={i:self.markers[i] for i,b in zip(self.ids,bits) if b}
                for _ in range(12):
                    H=board.update(visible)
                    self.assertIsNotNone(H)
                    np.testing.assert_allclose(H,initial,atol=1e-5)
                self.assertEqual(board.status,'fresh' if all(bits) else 'cached_verified')
                self.assertEqual(board.cache_info['cached_ids'],sorted(i for i,b in zip(self.ids,bits) if not b))
    def test_all_hidden_long_and_robot_still_locatable(self):
        b=BoardTracker(self.config);H=b.update(self.markers).copy()
        rid=self.config['robot_marker_id'];self.assertIn(rid,self.markers)
        for _ in range(300):self.assertIsNotNone(b.update({rid:self.markers[rid]}))
        np.testing.assert_allclose(b.last_H,H,atol=1e-5)
        self.assertTrue(gui.locate_robot({rid:self.markers[rid]},b.last_H,self.config)['detected'])
        self.assertEqual(b.cache_info['visible_ids'],[])
        self.assertEqual(b.cache_info['age_frames'][str(self.ids[0])],300)
    def test_bootstrap_requires_four(self):
        b=BoardTracker(self.config)
        self.assertIsNone(b.update({}));self.assertIsNone(b.update({self.ids[0]:self.markers[self.ids[0]]}))
        self.assertIsNotNone(b.update(self.markers))
    def test_filter_and_reacquire(self):
        b=BoardTracker(self.config);b.update(self.markers);i=self.ids[0];before=b.marker_cache[i].copy()
        b.update({i:self.markers[i]+2.})
        np.testing.assert_allclose(b.marker_cache[i],before+.4,atol=2e-4)
        frozen=b.marker_cache[i].copy();b.update({});np.testing.assert_array_equal(b.marker_cache[i],frozen)
        b.update(self.markers);self.assertEqual(b.status,'fresh')
    def test_camera_jump_invalidates_until_reset(self):
        b=BoardTracker(self.config);b.update(self.markers);i=self.ids[0]
        self.assertIsNone(b.update({i:self.markers[i]+20.}));self.assertTrue(b.cache_invalid)
        self.assertIsNone(b.update({}));self.assertIsNone(b.update(self.markers))
        b.clear_manual_polygon();self.assertIsNotNone(b.update(self.markers))
