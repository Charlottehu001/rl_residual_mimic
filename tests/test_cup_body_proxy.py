import unittest
import numpy as np
from perception.cup_body_proxy import frustum_mesh,body_rotation,camera_geometry,project

class CupBodyProxyTests(unittest.TestCase):
    def test_closed_solid_and_positive_volume(self):
        m=frustum_mesh(.3,.45)
        self.assertTrue(m.is_watertight)
        expected=np.pi*(.3**2+.3*.45+.45**2)/3
        self.assertAlmostEqual(m.volume,expected,places=3)
    def test_rotation_has_no_reflection(self):
        R=body_rotation(35,-17)
        np.testing.assert_allclose(R.T@R,np.eye(3),atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(R),1.)
    def test_scale_depth_ambiguity_preserves_projection(self):
        K=np.array([[5000.,0,500],[0,5000,500],[0,0,1]])
        p=[.3,.4,45,5,120,420,620]
        a=camera_geometry(p,3,K)[0];b=camera_geometry(p,6,K)[0]
        np.testing.assert_allclose(project(a,K),project(b,K),atol=1e-10)
        np.testing.assert_allclose(b,2*a)
    def test_invalid_radius_rejected(self):
        with self.assertRaises(ValueError):frustum_mesh(-.1,.4)

if __name__=='__main__':unittest.main()
