import unittest,json
from pathlib import Path
import numpy as np
from main import run,ROOT
from core.camera_observer import CameraHistory,PosePacket,relative_pose,world_pose,load_observer
class Tests(unittest.TestCase):
 def test_inference(self):
  r=list(run(json.loads((ROOT/'tests/sample.json').read_text())))
  self.assertEqual([x['valid'] for x in r],[True,True,True,False]);self.assertEqual(len(r[0]['state']),38);self.assertTrue(np.isfinite(r[0]['state']).all());self.assertEqual(r[0]['state'][25:33],[0]*8)
 def test_history(self):
  h=CameraHistory();self.assertIsNone(h.update(0.,np.zeros(8)));s=h.update(.04,np.zeros(8),PosePacket(.03,0.,0.,0.));self.assertEqual(s.sequence.shape,(12,15));self.assertRaises(ValueError,h.update,.04,np.zeros(8))
 def test_geometry(self):
  a=np.array([.2,.3,.5]);p=np.array([.4,.1,.8]);np.testing.assert_allclose(world_pose(relative_pose(p,a),a),p,atol=1e-6)
 def test_actor_mismatch(self):
  self.assertRaises(ValueError,load_observer,ROOT/'models/observer.pt',ROOT/'models/pair.json')
