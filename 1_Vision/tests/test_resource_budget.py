import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'Dashboard'))
import main as gui
from performance import frame_delay_ms, configure_opencv, configure_native_environment

class ResourceTests(unittest.TestCase):
    def test_pacing(self):
        self.assertEqual(frame_delay_ms(0,0),34)
        self.assertEqual(frame_delay_ms(0,.010),24)
        self.assertEqual(frame_delay_ms(0,.040),4)
        self.assertGreaterEqual(frame_delay_ms(0,0,25),40)

    def test_native_threads(self):
        old=cv2.getNumThreads()
        try:
            with patch.dict(os.environ,{'KKWAK_CV_THREADS':'1','KKWAK_CV_BLAS_THREADS':'1'}):
                configure_native_environment()
                self.assertEqual(os.environ['OPENBLAS_NUM_THREADS'],'1')
                self.assertEqual(configure_opencv(cv2),1)
        finally:
            cv2.setNumThreads(old)

    def test_undistort_cache_equivalence_and_invalidation(self):
        rng=np.random.default_rng(4)
        img=rng.integers(0,256,(480,640,3),dtype=np.uint8)
        K=np.array([[505.,0,316.],[0,498.,242.],[0,0,1.]])
        d=np.array([.07,-.03,.002,-.001,0.])
        cal=gui.CameraCalibration(640,480,K,d)
        with patch.object(cv2,'initUndistortRectifyMap',wraps=cv2.initUndistortRectifyMap) as m:
            a=cal.undistort(img); b=cal.undistort(img)
            self.assertEqual(m.call_count,1)
            np.testing.assert_array_equal(a,b)
            reference=cv2.undistort(img,K,d)
            diff=np.abs(reference.astype(int)-a.astype(int))
            self.assertLess(float(diff.mean()),.01)
            self.assertLess(float(np.mean(diff!=0)),.001)
            cal.undistort(cv2.resize(img,(320,240)))
            self.assertEqual(m.call_count,2)
            cal.dist[0]+=.01
            cal.undistort(img)
            self.assertEqual(m.call_count,3)
            with self.assertRaises(ValueError):cal.undistort(img[:200])

    def test_render_skip_same_measured_pose_and_terrain(self):
        c1=gui.read_config(None);c2=gui.read_config(None)
        c1['observer_export']=c2['observer_export']=True
        d1,d2=[gui.MarkerDetector(c['aruco_dictionary']) for c in (c1,c2)]
        b1,b2=[gui.BoardTracker(c) for c in (c1,c2)]
        m1,m2=[gui.MapReader(c) for c in (c1,c2)]
        img=gui.make_demo_image(c1,True)
        r1,_,_=gui.read_one_frame(img,d1,b1,m1,None,c1)
        r2,o,q=gui.read_one_frame(img,d2,b2,m2,None,c2,render=False)
        self.assertEqual(r1,r2);self.assertEqual(m1.terrain,m2.terrain)
        self.assertIsNone(o);self.assertIsNone(q)
        m1.locked=m2.locked=True
        with patch.object(b2,'warp',wraps=b2.warp) as warp, patch.object(gui,'draw_overlay',wraps=gui.draw_overlay) as draw:
            r2,o,q=gui.read_one_frame(img,d2,b2,m2,None,c2,render=False)
            self.assertEqual(warp.call_count,0);self.assertEqual(draw.call_count,0)
        r1,_,_=gui.read_one_frame(img,d1,b1,m1,None,c1)
        self.assertEqual(r1,r2);self.assertEqual(b1.status,b2.status)
        blank=np.full_like(img,230)
        r2,_,_=gui.read_one_frame(blank,d2,b2,m2,None,c2,render=False)
        self.assertIsNone(r2)

    def test_runtime_write_lock_preserves_old_record(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'state.json';p.write_text('{"old":1}')
            with patch.object(Path,'replace',side_effect=PermissionError('busy')) as replace, patch.object(gui.time,'sleep') as sleep:
                with self.assertRaises(PermissionError):gui.save_runtime_json(p,{'new':2})
                self.assertEqual(replace.call_count,1);sleep.assert_not_called()
            self.assertEqual(p.read_text(),'{"old":1}')
            self.assertEqual(list(Path(td).iterdir()),[p])
            gui.save_runtime_json(p,{'new':2});self.assertEqual(p.read_text(),'{"new":2}')

if __name__=='__main__':unittest.main()
