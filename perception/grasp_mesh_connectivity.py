"""Non-destructive connectivity diagnosis; never fill missing surfaces."""
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree
from PIL import Image, ImageDraw

from perception.grasp_candidate_review import ROOT, sha, f


def topology(mesh):
    edges, counts=np.unique(np.sort(mesh.edges,axis=1),axis=0,return_counts=True)
    boundary=edges[counts==1]
    nodes=np.unique(boundary)
    groups=trimesh.graph.connected_components(boundary,nodes=nodes,min_len=1) if len(nodes) else []
    lengths=np.linalg.norm(mesh.vertices[boundary[:,0]]-mesh.vertices[boundary[:,1]],axis=1)
    nearest=cKDTree(mesh.vertices[nodes]).query(mesh.vertices[nodes],k=2)[0][:,1] if len(nodes)>1 else []
    return {'vertices':len(mesh.vertices),'faces':len(mesh.faces),
            'boundary_edges':len(boundary),'nonmanifold_edges':int((counts>2).sum()),
            'watertight':bool(mesh.is_watertight),'boundary_groups':len(groups),
            'group_vertex_counts':sorted([len(g) for g in groups]),
            'group_diameters':sorted([float(np.linalg.norm(np.ptp(mesh.vertices[g],axis=0))) for g in groups]),
            'boundary_edge_length_min_median_max':np.quantile(lengths,[0,.5,1]).tolist() if len(lengths) else [],
            'boundary_nearest_vertex_min_median_max':np.quantile(nearest,[0,.5,1]).tolist() if len(nearest) else []}


def main():
    out=ROOT/'connectivity_audit_v1';out.mkdir(exist_ok=False)
    reports=[]
    board=Image.new('RGB',(1600,900),'#14202e');draw=ImageDraw.Draw(board)
    draw.text((25,15),'只检查连接：不补面、不训练、不替换物体',font=f(32),fill='white')
    for row,n in enumerate([0,15]):
        path=ROOT/f'object_mesh_frame{n}/predicted_mesh.ply';before=sha(path)
        mesh=trimesh.load(path,process=False);original=topology(mesh)
        trials=[]
        for digits in [8,7,6,5]:
            copy=mesh.copy();copy.merge_vertices(merge_tex=True,merge_norm=True,digits_vertex=digits)
            stats=topology(copy)
            stats['rounding_decimal_digits']=digits
            stats['max_nearest_vertex_change']=float(cKDTree(copy.vertices).query(mesh.vertices)[0].max())
            trials.append(stats)
        assert sha(path)==before
        reports.append({'frame':n,'mesh_sha256':before,'original':original,'merge_only_trials':trials})
        y=85+row*390
        draw.text((25,y),f'参考帧 {n}：原始断边 {original["boundary_edges"]}，边界组 {original["boundary_groups"]}',font=f(27),fill='white')
        with Image.open(ROOT/f'object_mesh_frame{n}/model_input.png') as im:
            im=im.convert('RGB');im.thumbnail((280,280));board.paste(im,(35,y+60))
        for j,t in enumerate(trials):
            draw.text((350,y+60+j*57),f'合并坐标保留{t["rounding_decimal_digits"]}位小数：断边 {t["boundary_edges"]}；闭合 {t["watertight"]}；最大顶点变化 {t["max_nearest_vertex_change"]:.2g}',font=f(24),fill='#9bdff3')
    draw.text((25,850),'尺度为模型归一化单位，不是米；闭合也不代表形状准确。源文件未修改。',font=f(25),fill='#ffda92')
    board.save(out/'diagnostic.jpg',quality=93)
    (out/'report.json').write_text(json.dumps({'trials':reports,'gt_used':False,'faces_filled':False,
        'source_meshes_modified':False,'metric_scale_known':False},indent=2))
    print(json.dumps(reports,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
