import unittest
import numpy as np
from perception.withdrawal_metrics import evaluate_withdrawal

class WithdrawalChecks(unittest.TestCase):
    def state(self,x=0,z=.05):
        return dict(phase='observe_clear',object_pose_world=[x,0,z,1,0,0,0],object_bottom_m=z-.05,pad_points_world=[[0,0,.25],[0,.08,.25]])
    def test_stationary(self):
        v=np.array([[0,0,-.05],[0,0,.05]])
        self.assertTrue(all(evaluate_withdrawal(self.state(),[self.state()],v)['checks'].values()))
    def test_follow_rejected(self):
        r=evaluate_withdrawal(self.state(),[self.state(z=.10)],np.array([[0,0,.05]]))
        self.assertFalse(r['checks']['withdraw_object_motion_below_5mm'])
        self.assertFalse(r['checks']['withdraw_bottom_within_5mm'])
    def test_peak_not_just_final(self):
        a=self.state(x=.01);a['phase']='withdraw'
        r=evaluate_withdrawal(self.state(),[a,self.state()],np.array([[0,0,.05]]))
        self.assertFalse(r['checks']['withdraw_object_motion_below_5mm'])
    def test_incomplete(self):
        with self.assertRaises(ValueError):evaluate_withdrawal(self.state(),[],np.zeros((1,3)))

if __name__=='__main__':unittest.main()
