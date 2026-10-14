"""Fixed-mesh silhouette consistency and explicit depth ambiguity lesson."""
import argparse
import json
import time
import cv2
import numpy as np
import trimesh
from scipy.optimize import differential_evolution, minimize
from scipy.spatial.transform import Rotation
from PIL import Image, ImageDraw, ImageOps
from perception.grasp_candidate_review import ROOT, SRC, sha, f

DEST=ROOT/'shape_projection_v1'


def project(vertices,p):
    camera=vertices@Rotation.from_euler('xyz',p[:3]).as_matrix().T
    return camera[:,:2]*p[3]+p[4:6]


def raster(uv,side,faces=None):
    mask=np.zeros((side,side),np.uint8)
    points=np.round(uv).astype(np.int32)
    if faces is None:
        cv2.fillConvexPoly(mask,cv2.convexHull(points),1)
    else:
        # Independent triangle fills compute union, not even/odd polygon XOR.
        for triangle in points[faces]:cv2.fillConvexPoly(mask,triangle,1)
    return mask.astype(bool)


def iou(a,b):
    return float(np.count_nonzero(a&b)/max(1,np.count_nonzero(a|b)))


def fit(vertices,target):
    side=target.shape[0]
    bounds=[(-np.pi,np.pi)]*3+[(side*.4,side*1.4),(side*.25,side*.75),(side*.25,side*.75)]
    objective=lambda p:1-iou(raster(project(vertices,p),side),target)
    de=differential_evolution(objective,bounds,seed=13,maxiter=90,popsize=8,tol=.0001,polish=False)
    local=minimize(objective,de.x,method='Powell',bounds=bounds,options={'maxiter':60,'xtol':.0001,'ftol':.00001})
    best=min([de,local],key=lambda r:r.fun)
    return best.x,{'hull_iou':1-float(best.fun),'de_evaluations':int(de.nfev),
                   'local_evaluations':int(local.nfev),'solver_success':bool(best.success)}


def self_test():
    vertices=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,1.],[1.,1.,1.]])
    p=np.array([0.,0.,0.,20.,30.,30.]);uv=project(vertices,p)
    changed=vertices.copy();changed[:,2]*=.25
    assert np.allclose(uv,project(changed,p))
    assert iou(raster(uv,80),raster(project(changed,p),80))==1
    assert iou(np.ones((3,3),bool),np.zeros((3,3),bool))==0
    mesh=trimesh.creation.box();p=np.array([.3,.2,.1,25.,40.,40.])
    assert iou(raster(project(mesh.vertices,p),80),raster(project(mesh.vertices,p),80,mesh.faces))>.97
    print('4 projection/IoU safety checks passed')


def main():
    DEST.mkdir(exist_ok=False)
    segmentation=json.loads((ROOT/'object_segmentation/report.json').read_text())
    assert segmentation['gt_inputs_used'] is False and segmentation['network_finetuned'] is False
    source_manifest=json.loads((SRC/'rgb_manifest.json').read_text())
    repair=json.loads((ROOT/'connectivity_fix_v1/report.json').read_text())
    meshes={};hashes={}
    for n in [0,15]:
        path=ROOT/f'connectivity_fix_v1/frame{n}/predicted_mesh.ply'
        digest=sha(path);assert digest==next(r for r in repair['results'] if r['frame']==n)['output_sha256']
        mesh=trimesh.load(path,process=False)
        # Translation of canonical origin only, no rescaling/deformation.
        meshes[n]=(np.asarray(mesh.vertices)-mesh.bounds.mean(axis=0),mesh.faces)
        hashes[n]=digest
    board=Image.new('RGB',(1500,1120),'#14202e');draw=ImageDraw.Draw(board)
    draw.text((20,15),'固定三维形状 → 对齐两张RGB；绿：预测区域，橙：网格投影',font=f(28),fill='white')
    results=[];first=None
    for row,frame in enumerate([0,15]):
        rgbpath=SRC/f'{frame:06d}.png';maskpath=ROOT/'object_segmentation'/f'{frame:06d}_mask.png'
        assert sha(rgbpath)==source_manifest['frames'][frame]['input_sha256']
        assert sha(maskpath)==next(r for r in segmentation['frames'] if r['image']==rgbpath.name)['mask_sha256']
        image=Image.open(rgbpath).convert('RGB');mask=np.array(Image.open(maskpath))>0
        ys,xs=np.where(mask);center=np.array([(xs.min()+xs.max())/2,(ys.min()+ys.max())/2])
        size=int(np.ceil(max(np.ptp(xs)+1,np.ptp(ys)+1)*1.5));lo=np.floor(center-size/2).astype(int)
        crop=tuple(np.r_[lo,lo+size]);side=128
        target=np.array(Image.fromarray(mask).crop(crop).resize((side,side),Image.Resampling.NEAREST))>0
        tile=ImageOps.contain(image.crop(crop),(480,480));y=100+row*480
        board.paste(tile,(10,y));draw.text((10,y-38),f'原始RGB 帧{frame}',font=f(25),fill='white')
        for col,n in enumerate([0,15]):
            started=time.monotonic();vertices,faces=meshes[n]
            p,stats=fit(vertices,target)
            uv=project(vertices,p);exact=raster(uv,side,faces)
            stats['triangle_iou']=iou(exact,target)
            fulluv=uv*size/side+lo
            fullpred=np.zeros(mask.shape,np.uint8)
            for tri in np.round(fulluv).astype(np.int32)[faces]:cv2.fillConvexPoly(fullpred,tri,1)
            stats['native_resolution_triangle_iou']=iou(fullpred>0,mask)
            arr=np.array(image)
            for m,color in [(mask,(70,255,110)),(fullpred>0,(255,170,35))]:
                contours,_=cv2.findContours(m.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(arr,contours,-1,color,1)
            x=(col+1)*500+10
            board.paste(ImageOps.contain(Image.fromarray(arr).crop(crop),(480,480)),(x,y))
            draw.text((x,y-38),f'网格{n} → RGB{frame}：{stats["native_resolution_triangle_iou"]:.3f}',font=f(24),fill='#ffce80')
            result={'mesh_reference_frame':n,'rgb_frame':frame,'parameters':p.tolist(),
                    'parameters_order':['rx','ry','rz','isotropic_pixels_scale','u','v'],
                    'crop_xyxy':list(map(int,crop)),'optimization_side':side,**stats,
                    'seconds':time.monotonic()-started,'mesh_sha256':hashes[n],
                    'rgb_sha256':sha(rgbpath),'predicted_mask_sha256':sha(maskpath)}
            results.append(result);print(json.dumps(result),flush=True)
            if first is None:first=(vertices,faces,p,image,crop,exact)
    draw.text((20,1070),'数值是对预测区域的拟合，不是真值准确率；相机未标定，不输出真实6D位姿。',font=f(25),fill='#ffdc92')
    board.save(DEST/'projection_comparison.jpg',quality=94)
    report={'fits':results,'gt_used':False,'network_trained':False,'target_geometry_optimization':True,
        'vertex_geometry_changed':False,'metric_scale_known':False,'camera_model':'orthographic approximation, not calibrated',
        'optimization':'One fixed DE seed13 then Powell; projected convex hull objective; exact triangle-union masks audited afterwards',
        'selection':'same two existing unoccluded references, exploratory fit, not held-out evaluation',
        'limitations':['Independent projection scale and rotation per image; not shared metric pose or video tracking.',
                       'Predicted masks may be wrong; fitting their silhouette ignores texture, interior and contact.',
                       'Finite optimization cannot certify best alignment; low IoU alone does not isolate shape error.'],
        'robot_commands_generated':False}
    (DEST/'report.json').write_text(json.dumps(report,indent=2))
    for n in [0,15]:assert sha(ROOT/f'connectivity_fix_v1/frame{n}/predicted_mesh.ply')==hashes[n]


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--self-test',action='store_true');args=parser.parse_args()
    if args.self_test:self_test()
    else:main()
