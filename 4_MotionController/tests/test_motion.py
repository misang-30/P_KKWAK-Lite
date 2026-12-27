import unittest,json,hashlib
import numpy as np
from main import ROOT,predict,load_policy
class MotionTest(unittest.TestCase):
 def test_pair(self):
  pair=json.loads((ROOT/'models/pair.json').read_text()); self.assertEqual(hashlib.sha256((ROOT/'models/actor.pt').read_bytes()).hexdigest(),pair['actor_sha256'])
 def test_inference(self):
  model=load_policy(ROOT/'models/actor.pt'); data=json.loads((ROOT/'tests/sample.json').read_text()); a=predict(model,**data); self.assertEqual(model.controller[0].in_features,110); self.assertEqual(len(a['normalized_action']),8); self.assertTrue(np.isfinite(a['raw_actor']).all()); self.assertTrue((np.abs(a['normalized_action'])<=1).all()); self.assertEqual(a,predict(model,**data))
 def test_invalid(self):
  with self.assertRaises(ValueError): predict(None,[],[0,0,0],[[1,0,0]])
