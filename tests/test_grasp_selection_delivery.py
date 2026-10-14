import json
import tempfile
import unittest
from pathlib import Path

import trimesh

from perception.grasp_selection_delivery import mesh_audit, sha


class MeshAuditTest(unittest.TestCase):
    def test_open_triangle_not_repaired(self):
        with tempfile.TemporaryDirectory(prefix='grasp_audit_') as directory:
            folder=Path(directory)
            path=folder/'predicted_mesh.ply'
            trimesh.Trimesh(vertices=[[0,0,0],[1,0,1],[0,1,1]],
                            faces=[[0,1,2]],process=False).export(path)
            before=sha(path)
            result=mesh_audit(folder)
            self.assertEqual(sha(path),before)
            self.assertEqual(result['faces'],1)
            self.assertEqual(result['largest_component_faces'],1)
            self.assertEqual(result['boundary_edges'],3)
            self.assertFalse(result['watertight'])
            self.assertEqual(json.loads((folder/'topology.json').read_text()),result)

    def test_closed_box(self):
        with tempfile.TemporaryDirectory(prefix='grasp_audit_') as directory:
            folder=Path(directory)
            trimesh.creation.box().export(folder/'predicted_mesh.ply')
            result=mesh_audit(folder)
            self.assertEqual(result['faces'],12)
            self.assertEqual(result['largest_component_faces'],12)
            self.assertEqual(result['boundary_edges'],0)
            self.assertTrue(result['watertight'])


if __name__=='__main__':
    unittest.main()
