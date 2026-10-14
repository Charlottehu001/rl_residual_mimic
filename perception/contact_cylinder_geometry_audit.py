"""Measure the actual single-image mesh; never repair or substitute geometry."""
import json
import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont, ImageOps
from perception.contact_cylinder_prepare import ROOT
from perception.contact_hawor_bridge import sha
from perception.cup_body_proxy import FONT
from perception.grasp_mesh_connectivity import topology

def main():
    out=ROOT/'geometry_audit';out.mkdir(exist_ok=False)
    p=ROOT/'mesh_frame0/predicted_mesh.ply';digest=sha(p);mesh=trimesh.load(p,process=False)
    original=topology(mesh);center=mesh.vertices.mean(0)
    _,_,basis=np.linalg.svd(mesh.vertices-center,full_matrices=False)
    coordinates=(mesh.vertices-center)@basis.T
    spans=np.ptp(coordinates,axis=0);order=np.argsort(spans)[::-1];coordinates=coordinates[:,order];spans=spans[order]
    # A connectivity-only diagnostic, no saved replacement and no filling.
    merged=mesh.copy();merged.merge_vertices(merge_tex=True,merge_norm=True,digits_vertex=7)
    report=dict(gt_inputs_used=False,mesh_sha256=digest,source_mesh_modified=False,faces_filled=False,
                original=original,merge_7_digits_diagnostic=topology(merged),
                principal_axis_spans_normalized=spans.tolist(),smallest_to_middle_span=float(spans[2]/spans[1]),
                metric_scale_known=False,contact_verified=False,isaac_import_approved=False,
                rejection='qualitative flattened body and inferred back surface; no independent shape validation',
                interpretation='PCA spreads describe predicted geometry only, not true diameters or reconstruction accuracy')
    assert sha(p)==digest
    font=ImageFont.truetype(FONT,23);board=Image.new('RGB',(1500,690),'#14202e');d=ImageDraw.Draw(board)
    d.text((15,12),'圆柱罐网格检查：保持原网格，不补洞、不替换成标准圆柱',font=font,fill='white')
    for col,(a,b,name) in enumerate([(1,0,'正交视图 A'),(2,0,'正交视图 B'),(1,2,'正交视图 C')]):
        xy=coordinates[:,[a,b]];xy-=xy.mean(0);xy=xy*(420/spans[0]);xy+=np.array([col*500+250,295])
        for x,y in xy:d.point((int(x),int(y)),fill='#72ddec')
        d.text((col*500+20,65),name,font=font,fill='white')
    lines=[f'三个主方向跨度：{spans[0]:.3f} / {spans[1]:.3f} / {spans[2]:.3f}（非米制）',
           f'最小/中间跨度：{spans[2]/spans[1]:.3f}；这是预测形状描述，不是真实直径比',
           f'原始边界边：{original["boundary_edges"]}；仅合并近重合顶点后：{report["merge_7_digits_diagnostic"]["boundary_edges"]}',
           '尚不批准作为接触/碰撞几何；闭合与否和三维形状正确与否是两项不同检查']
    for i,line in enumerate(lines):d.text((20,535+i*35),line,font=font,fill='#ffe099')
    board.save(out/'diagnostic.jpg',quality=94);(out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report))

if __name__=='__main__':main()
