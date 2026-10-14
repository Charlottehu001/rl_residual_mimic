import unittest
from perception.hand_temporal_labels import associate

def hand(side,x=0):return {'handedness':side,'handedness_score':.9,'detection_score':.9,'predicted_box':[x,0,x+100,100]}
class TemporalLabelTests(unittest.TestCase):
 def test_short_label_error_repaired_without_boxes_changed(self):
  frames=[{'hands':[hand('Left' if i==4 else 'Right',i)]} for i in range(10)]
  out,tracks,n=associate(frames);self.assertEqual(n,1);self.assertEqual(out[4]['hands'][0]['handedness'],'Right')
  self.assertEqual(out[4]['hands'][0]['predicted_box'],frames[4]['hands'][0]['predicted_box'])
 def test_no_fill_and_no_join_across_long_gap(self):
  frames=[{'hands':[hand('Left')]}]*5+[{'hands':[]}]*3+[{'hands':[hand('Right')]}]*5
  out,tr,n=associate(frames);self.assertEqual(len(tr),2);self.assertTrue(all(not f['hands'] for f in out[5:8]));self.assertEqual(n,0)
 def test_no_forced_one_hand_each_side(self):
  frames=[{'hands':[hand('Left'),hand('Left',300)]} for _ in range(10)]
  out,tr,n=associate(frames);self.assertEqual(n,0);self.assertEqual([h['handedness'] for h in out[5]['hands']],['Left','Left'])
 def test_ambiguous_track_keeps_raw(self):
  frames=[{'hands':[hand('Left' if i%2 else 'Right')]} for i in range(10)]
  out,tr,n=associate(frames);self.assertFalse(tr[0]['resolved']);self.assertEqual(n,0)
if __name__=='__main__':unittest.main()
