import tempfile
import unittest
from pathlib import Path
from perception.rgb_grasp_case import checked_rgb_path
from perception.pinch_diagnostics import digest

class RGBGraspCaseTests(unittest.TestCase):
    def test_legacy_or_external_mesh_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/'tools/object_cad.ply';p.parent.mkdir();p.write_text('legacy')
            with self.assertRaises(ValueError):checked_rgb_path('tools/object_cad.ply',digest(p),root)
    def test_changed_prediction_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/'artifacts/rgb_only/predicted.ply';p.parent.mkdir(parents=True);p.write_text('predicted')
            old=digest(p);self.assertEqual(checked_rgb_path(str(p.relative_to(root)),old,root),p)
            p.write_text('changed')
            with self.assertRaises(ValueError):checked_rgb_path(str(p.relative_to(root)),old,root)
    def test_symlink_escape_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);p=root/'outside.ply';p.write_text('old mesh');link=root/'artifacts/rgb_only/proxy.ply';link.parent.mkdir(parents=True);link.symlink_to(p)
            with self.assertRaises(ValueError):checked_rgb_path(str(link.relative_to(root)),digest(p),root)

if __name__=='__main__':unittest.main()
