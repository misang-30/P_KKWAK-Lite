import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import unittest,time
from unittest.mock import patch
import numpy as np,cv2
import vision_core as gui
from homography import BoardTracker
from stable_geometry import fit_measured_corners,checked_geometry

class StudioGeometryTests(unittest.TestCase):
    def setUp(self):
        self.c=gui.read_config(None);self.c.update(studio_homography=True,homography_bootstrap_frames=3,homography_all_hidden_limit_s=2.)
        self.d=gui.MarkerDetector(self.c['aruco_dictionary']);self.img=gui.make_demo_image(self.c,True);self.m=self.d.detect(self.img)
    def ready(self):
        b=BoardTracker(self.c)
        self.assertIsNone(b.update(self.m));self.assertIsNone(b.update(self.m));self.assertIsNotNone(b.update(self.m));return b
    def test_stable_bootstrap_and_freeze(self):
        b=self.ready();b.geometry_locked=True;H=b.last_H.copy();self.assertIsNotNone(b.update({0:self.m[0]+1}));np.testing.assert_array_equal(H,b.last_H)
        self.assertIsNotNone(b.update({k:v+1 for k,v in self.m.items()}));np.testing.assert_array_equal(H,b.last_H)
    def test_partial_does_not_bootstrap(self):
        b=BoardTracker(self.c)
        for i in range(10):self.assertIsNone(b.update({0:self.m[0]}))
        self.assertIsNone(b.update(self.m));self.assertIsNone(b.update(self.m));self.assertIsNotNone(b.update(self.m))
    def test_camera_move_invalidates(self):
        b=self.ready();self.assertIsNone(b.update({0:self.m[0]+20}));self.assertTrue(b.cache_invalid);self.assertIsNone(b.update(self.m));b.clear_manual_polygon();self.assertFalse(b.cache_invalid)
    def test_all_hidden_expiry(self):
        with patch('homography.time.perf_counter',return_value=10):b=self.ready()
        with patch('homography.time.perf_counter',return_value=11):self.assertIsNotNone(b.update({}))
        with patch('homography.time.perf_counter',return_value=13):self.assertIsNone(b.update({}));self.assertEqual(b.cache_info['reason'],'all_markers_hidden_timeout')
        with patch('homography.time.perf_counter',return_value=13.1):self.assertIsNotNone(b.update(self.m))
    def test_reconnect_requires_four(self):
        b=self.ready();b.coherent.needs_full_check=True
        self.assertIsNone(b.update({0:self.m[0]}));self.assertIsNotNone(b.update(self.m))
    def test_measured_fit_and_bad_marker(self):
        layout={str(i):np.array([[x,y],[x+5,y],[x+5,y+5],[x,y+5]],float) for i,(x,y) in enumerate([(-8,0),(73,0),(73,65),(-8,65)])}
        H=np.array([[8,.6,180],[.2,7,110],[.001,.002,1]],float)
        markers={i:cv2.perspectiveTransform(q.reshape(-1,1,2),H).reshape(4,2).astype(np.float32) for i,q in enumerate(layout.values())}
        markers[0][1]+=np.array([8,0])
        h,poly,q=fit_measured_corners(markers,list(range(4)),layout,(70,70),(600,600))
        self.assertGreaterEqual(q['inliers'],15);self.assertLess(q['rms_px'],.001)
        samples=np.array([[10.,10.],[35.,35.],[60.,60.]]);p=cv2.perspectiveTransform(samples.reshape(-1,1,2),H);out=cv2.perspectiveTransform(p,h).reshape(-1,2)
        np.testing.assert_allclose(out,samples*599/70,atol=.001)
        markers[3]+=np.array([60.,20.]);
        with self.assertRaises(ValueError):fit_measured_corners(markers,list(range(4)),layout,(70,70),(600,600))
    def test_mirrored_or_horizon_rejected(self):
        with self.assertRaises(ValueError):checked_geometry(np.diag([-1.,1.,1.]),600,600,2500)
        with self.assertRaises(ValueError):checked_geometry(np.linalg.inv(np.array([[1.,0,0],[0,1.,0],[.01,0,-1.]])),600,600,2500)
    def test_manual_moved(self):
        b=BoardTracker(self.c);b.set_manual_polygon([[100,100],[700,100],[700,700],[100,700]])
        self.assertIsNotNone(b.update(self.m));self.assertIsNone(b.update({0:self.m[0]+20}))
    def test_real_config_synthetic_pipeline(self):
        from pathlib import Path
        c=gui.read_config(str(Path(gui.PROJECT_DIR)/'config_5x5.json'));c['observer_export']=False
        d=gui.MarkerDetector(c['aruco_dictionary']);b=BoardTracker(c);m=gui.MapReader(c)
        frame=gui.make_demo_image(c,False)
        for _ in range(c['homography_bootstrap_frames']):gui.read_one_frame(frame,d,b,m,None,c)
        self.assertEqual(b.status,'fresh');self.assertNotIn(gui.UNKNOWN,np.asarray(m.terrain));m.locked=True
        r,*_=gui.read_one_frame(gui.make_demo_image(c,True),d,b,m,None,c)
        self.assertEqual((r['row'],r['col']),(2,1))
