import tempfile
import unittest
from pathlib import Path
import numpy as np
import json
from PIL import Image
from perception.mvp_eval_prepare import ROOT,sha
from perception.mvp_eval_metrics import acceleration,root_relative,similarity_error,require_prediction_lock

class MetricsTests(unittest.TestCase):
    def test_truth_access_gate_requires_lock(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):require_prediction_lock(Path(d))
    def test_translation_removed_not_scale(self):
        j=np.arange(63).reshape(21,3)*.001
        np.testing.assert_allclose(root_relative(j+7),root_relative(j),atol=1e-14)
        self.assertGreater(np.linalg.norm(root_relative(j*2)-root_relative(j)),0)
    def test_irregular_timestamps_constant_acceleration(self):
        t=np.array([0,.03,.08,.11,.15]);x=t[:,None,None]**2*np.ones((1,21,3))
        np.testing.assert_allclose(acceleration(t,x),2,atol=1e-12)
    def test_duplicate_timestamp_rejected(self):
        with self.assertRaises(ValueError):acceleration([0,0,1],np.zeros((3,21,3)))
    def test_similarity_diagnostic(self):
        p=np.random.default_rng(0).normal(size=(21,3));r=np.array([[0,-1,0],[1,0,0],[0,0,1]])
        self.assertLess(similarity_error(p,p@r*2+4),1e-12)
    def test_actual_frozen_rgb_and_crops(self):
        data=json.loads((ROOT/'inputs.json').read_text())
        self.assertEqual(len(data['frames']),750)
        self.assertEqual(len(data['instances']),1438)
        for r in data['frames']:self.assertEqual(sha(ROOT/r['rgb']),r['rgb_sha256'])
        for r in data['instances']:
            self.assertEqual(sha(ROOT/r['crop']),r['crop_sha256'])
            im=np.asarray(Image.open(ROOT/r['crop']))
            self.assertEqual(im.shape,(256,256,3))
            self.assertFalse(im[:,:32].any());self.assertFalse(im[:,224:].any())
    def test_actual_prediction_lock_intact(self):
        require_prediction_lock()
    def test_clockwise_camera_transform(self):
        r=np.array([[0,-1,0],[1,0,0],[0,0,1]])
        np.testing.assert_array_equal(r@np.array([1,2,3]),[-2,1,3])
        np.testing.assert_array_equal(r.T@r,np.eye(3))

if __name__=='__main__':unittest.main()
