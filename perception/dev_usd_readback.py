"""Read actual delivered USD assets back with Isaac's USD library, CPU only."""
import hashlib,json
from pathlib import Path
import numpy as np,trimesh
from pxr import Usd,UsdGeom,UsdPhysics

ROOT=Path('artifacts/rgb_only/DEV-SUCCESS-2026-10-10')
FULL=Path('artifacts/rgb_only/DEV-FULL-EPISODES-2026-10-10')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    rows=[]
    for clip in ['D01','D03','D04']:
        p=FULL/'physics_robot_repaired_v2'/clip;case=json.loads((p/'protocol.json').read_text())['case'];path=p/'rgb_body_proxy.usda';stage=Usd.Stage.Open(str(path));root=stage.GetDefaultPrim();obj=UsdGeom.Mesh(stage.GetPrimAtPath('/Object/Mesh'));points=np.asarray(obj.GetPointsAttr().Get());indices=np.asarray(obj.GetFaceVertexIndicesAttr().Get());counts=np.asarray(obj.GetFaceVertexCountsAttr().Get());expected=trimesh.load(case['geometry']['path'],process=False);vertices=np.asarray(expected.vertices)*case['simulation']['assumed_object_height_m']
        assert points.shape==vertices.shape;error=float(np.abs(points-vertices).max());assert error<1e-7
        assert np.all(counts==3) and np.array_equal(indices,expected.faces.ravel())
        assert UsdGeom.GetStageMetersPerUnit(stage)==1 and UsdGeom.GetStageUpAxis(stage)=='Z'
        rigid=UsdPhysics.RigidBodyAPI(root);assert rigid and not rigid.GetKinematicEnabledAttr().Get()
        collision=UsdPhysics.CollisionAPI(obj.GetPrim());assert collision and collision.GetCollisionEnabledAttr().Get()
        approximation=UsdPhysics.MeshCollisionAPI(obj.GetPrim()).GetApproximationAttr().Get();assert approximation==case['simulation']['collision_approximation']
        mass=UsdPhysics.MassAPI(root).GetMassAttr().Get();assert abs(mass-case['simulation']['mass_kg'])<1e-7
        material=UsdPhysics.MaterialAPI(stage.GetPrimAtPath('/Object/PhysicsMaterial'));sf=material.GetStaticFrictionAttr().Get();df=material.GetDynamicFrictionAttr().Get();assert abs(sf-case['simulation']['static_friction'])<1e-7 and abs(df-case['simulation']['dynamic_friction'])<1e-7
        rows.append(dict(clip=clip,usd_sha256=sha(path),planned_mesh_sha256=sha(case['geometry']['path']),vertices=len(points),faces=len(counts),max_vertex_readback_error_m=error,all_triangle_indices_identical=True,meters_per_unit=1,z_up=True,dynamic_not_kinematic=True,collision_enabled=True,collision_approximation=approximation,mass_kg=mass,static_friction=sf,dynamic_friction=df))
    report=dict(rows=rows,USD_version=Usd.GetVersion(),scope='CPU readback of delivered nominal object assets; visual topology and physical declarations, not a real-world shape or cooked-collision accuracy certificate',new_simulation=False,implementation_sha256=sha(__file__))
    (ROOT/'usd_asset_readback.json').write_text(json.dumps(report,indent=2));print('USD_READBACK',len(rows),'assets',[(r['vertices'],r['faces'],r['max_vertex_readback_error_m']) for r in rows],flush=True)

if __name__=='__main__':main()
