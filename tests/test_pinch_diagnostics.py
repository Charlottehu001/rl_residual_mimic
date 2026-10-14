import unittest
import numpy as np
from perception.pinch_diagnostics import adjacent_delta, side_record, prediction_folder


class PinchDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(12)
        self.v = rng.normal(size=(1, 778, 3)) * .01
        self.v[:, :, 2] += 1
        self.K = np.array([[200., 0, 100], [0, 200, 100], [0, 0, 1]])

    def record(self, v=None, side=None, K=None):
        return side_record(self.v if v is None else v,
                           np.array([0]) if side is None else side,
                           self.K if K is None else K, 200, 200, 0)

    def test_missing_and_duplicates_never_become_closed_hand(self):
        for v, s, reason in [(self.v[:0], np.array([]), 'missing'),
                             (np.repeat(self.v, 2, axis=0), np.array([0, 0]), 'ambiguous_side')]:
            r = self.record(v, s)
            self.assertFalse(r['trace_valid'])
            self.assertIsNone(r['relative_gap'])
            self.assertEqual(r['reason'], reason)

    def test_no_differencing_over_gap(self):
        actual = adjacent_delta([[1., 3.], [np.nan, 2.], [.4, 1.], [.3, 0.]])
        self.assertTrue(np.isnan(actual[2, 0]))
        self.assertAlmostEqual(actual[3, 0], -.1)
        self.assertEqual(actual[2, 1], -1)

    def test_relative_gap_invariant_to_uniform_scale(self):
        a, b = self.record(), self.record(self.v * 7)
        self.assertTrue(a['trace_valid'] and b['trace_valid'])
        self.assertAlmostEqual(a['relative_gap'], b['relative_gap'])
        np.testing.assert_allclose(a['tip_uv'], b['tip_uv'])

    def test_outside_or_behind_camera_is_not_trace(self):
        outside = self.v + np.array([10, 0, 0])
        behind = self.v * np.array([1, 1, -1])
        self.assertEqual(self.record(outside)['reason'], 'tips_outside_image')
        self.assertEqual(self.record(behind)['reason'], 'behind_camera')

    def test_non_rgb_source_rejected(self):
        with self.assertRaises(ValueError):
            prediction_folder('../../hot3d/annotations', 'mint')


if __name__ == '__main__':
    unittest.main()
