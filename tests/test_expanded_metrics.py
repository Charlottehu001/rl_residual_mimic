import tempfile,unittest
from pathlib import Path
import numpy as np
from perception.expanded_summary import temporal,longest
class ExpandedMetricTests(unittest.TestCase):
 def test_temporal_ignores_translation_scale_and_does_not_bridge_gap(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);rng=np.random.default_rng(7);a=rng.normal(size=(778,3))
   for i,v in [(0,a),(1,a*2+10),(3,-a)]:np.savez(p/f'{i:06d}_predicted_mesh.npz',vertices=v[None],right=[1],camera_translation=[[0,0,1]])
   r=temporal(p,{'frames':[{'hand_count':x} for x in [1,1,0,1]]})
   self.assertEqual(r['temporal_pairs'],1);self.assertLess(r['pose_shape_change_p95_percent_radius'],1e-10)
 def test_duplicate_side_is_not_treated_as_tracked_hand(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp);a=np.random.default_rng(7).normal(size=(2,778,3))
   for i in [0,1]:np.savez(p/f'{i:06d}_predicted_mesh.npz',vertices=a,right=[0,0],camera_translation=[[0,0,1]]*2)
   r=temporal(p,{'frames':[{'hand_count':2}]*2});self.assertEqual(r['temporal_pairs'],0);self.assertIsNone(r['pose_shape_change_p50_percent_radius'])
 def test_empty_run_keeps_sequence_boundaries(self):
  self.assertEqual(longest([True,True,False,True]),2)
if __name__=='__main__':unittest.main()
