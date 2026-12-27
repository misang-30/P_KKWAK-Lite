import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import unittest,sys
from pathlib import Path
from unittest.mock import patch
import numpy as np,cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Mapper'))
from aruco_detector import MarkerDetector

class EnhancedTracking(unittest.TestCase):
    def setUp(self):
        self.d=MarkerDetector('DICT_4X4_50');self.im=np.full((240,320),255,np.uint8)
        self.im[80:160,120:200]=cv2.aruco.generateImageMarker(self.d.dictionary,10,80)
        self.im=cv2.cvtColor(self.im,cv2.COLOR_GRAY2BGR)
    def test_real_id_then_flow_not_promoted(self):
        self.assertIn(10,self.d.detect(self.im,[10]));self.assertIn(10,self.d.tracking_info['measured_ids'])
        shifted=np.roll(self.im,2,axis=1)
        # Simulate decode failure on this image while LK can still track the pattern.
        with patch.object(self.d,'_detect_gray',return_value={}):found=self.d.detect(shifted,[10])
        self.assertNotIn(10,found);self.assertNotIn(10,self.d.tracking_info['measured_ids'])
        self.assertIsNotNone(self.d.tracking_info['optical_flow'])
    def test_missing_and_duplicate_not_accepted(self):
        blank=np.full_like(self.im,255);self.assertNotIn(10,self.d.detect(blank,[10]))
        duplicate=self.im.copy();duplicate[10:70,10:70]=cv2.resize(self.im[80:160,120:200],(60,60),interpolation=cv2.INTER_NEAREST)
        self.assertNotIn(10,self.d.detect(duplicate,[10]))

class SecondaryMarkerTests(unittest.TestCase):
    def test_secondary_requires_calibration_and_is_genuine(self):
        import vision_core as gui
        config=gui.read_config(None)
        corners=np.array([[270,270],[330,270],[330,330],[270,330]],dtype=np.float32)
        self.assertIsNone(gui.locate_robot_multi({11:corners},np.eye(3),config))
        config['robot_secondary_markers']=[dict(id=11,forward_cells=0.,right_cells=0.,heading_offset_deg=0.,validated=True)]
        pose=gui.locate_robot_multi({11:corners},np.eye(3),config)
        self.assertTrue(pose['detected']);self.assertEqual(pose['marker_id'],11);self.assertTrue(pose['secondary_calibrated'])
        other=corners+np.array([80,0],dtype=np.float32)
        self.assertIsNone(gui.locate_robot_multi({10:other,11:corners},np.eye(3),config))
