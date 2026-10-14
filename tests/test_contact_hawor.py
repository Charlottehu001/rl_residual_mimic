import unittest
import numpy as np
from perception.contact_hawor_bridge import full_translation
from perception.cup_body_proxy import camera_geometry,project
from perception.contact_translation_fit import solve_translation

class ContactBridgeTests(unittest.TestCase):
    def test_author_full_camera_equation(self):
        row=dict(width=960,height=960,center=[400,650],box_size=300,side='Right')
        pc=np.array([.7,.02,-.03]);ct=[pc[1],pc[2],2*5000/(256*pc[0])]
        expected=[pc[1]+2*(400-480)/(300*.7),pc[2]+2*(650-480)/(300*.7),2*np.hypot(960,960)/(300*.7)]
        np.testing.assert_allclose(full_translation(row,ct,5000,256),expected)
    def test_left_camera_sign(self):
        row=dict(width=960,height=960,center=[480,480],box_size=300,side='Left')
        self.assertAlmostEqual(full_translation(row,[.2,.3,40],5000,256)[0],-.2)
    def test_invalid_depth_rejected(self):
        with self.assertRaises(ValueError):full_translation({},[0,0,-1],5000,256)
    def test_depth_scale_ambiguity_preserves_projection(self):
        k=np.array([[1300,0,480],[0,1300,480],[0,0,1.]])
        p=[.25,.27,45,5,123,510,740]
        a=camera_geometry(p,.75,k)[0];b=camera_geometry(p,1.25,k)[0]
        np.testing.assert_allclose(project(a,k),project(b,k),atol=1e-10)
        self.assertGreater(np.linalg.norm(a-b),0)
    def test_translation_fit_recovers_synthetic_position(self):
        k=np.array([[1300,0,480],[0,1300,480],[0,0,1.]])
        j=np.random.default_rng(8).normal(size=(21,3))*.04
        expected=np.array([.08,.12,1.2]);target=project(j+expected,k)
        result=solve_translation(j,target,k,[.01,.06,.9])
        self.assertTrue(result.success)
        np.testing.assert_allclose(result.x,expected,atol=1e-7)

if __name__=='__main__':unittest.main()
