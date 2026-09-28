"""Reject annotation/path contamination before any payload hash/read."""
import tempfile
import unittest
from pathlib import Path
from perception.handflow_baseline import validate_rgb_paths


class InputBoundary(unittest.TestCase):
    def manifest(self):
        return dict(annotation_payloads_read=False,frames=[dict(image=f'{i:06d}.png') for i in range(150)])

    def test_allowed_rgb(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(len(validate_rgb_paths(Path(d),self.manifest())),150)

    def test_annotation_traversal_and_absolute_path(self):
        for name in ['000000.hands.json','../000000.png','/tmp/000000.png']:
            m=self.manifest();m['frames'][0]['image']=name
            with self.assertRaises(ValueError):validate_rgb_paths(Path('/tmp'),m)

    def test_duplicate_and_annotation_flag(self):
        m=self.manifest();m['frames'][1]=m['frames'][0]
        with self.assertRaises(ValueError):validate_rgb_paths(Path('/tmp'),m)
        m=self.manifest();m['annotation_payloads_read']=True
        with self.assertRaises(ValueError):validate_rgb_paths(Path('/tmp'),m)

    def test_symlink(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'000000.png').symlink_to('/tmp/forbidden.png')
            with self.assertRaises(ValueError):validate_rgb_paths(root,self.manifest())


if __name__=='__main__':unittest.main()
