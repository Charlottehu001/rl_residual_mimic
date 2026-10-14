"""Numerical seam repair: no surface completion, training, or robot execution."""
import argparse
import json
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from PIL import Image, ImageDraw
from perception.grasp_mesh_connectivity import topology
from perception.grasp_candidate_review import ROOT, sha, f


def weld(mesh,tolerance=3e-7):
    vertices=np.asarray(mesh.vertices)
    pairs=cKDTree(vertices).query_pairs(tolerance,output_type='ndarray')
    parent=np.arange(len(vertices))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for a,b in pairs:
        a,b=find(a),find(b);parent[max(a,b)]=min(a,b)
    roots=np.array([find(i) for i in range(len(vertices))])
    used,inverse=np.unique(roots,return_inverse=True)
    for root in used:
        group=vertices[roots==root]
        if len(group)>1 and np.max(np.linalg.norm(group[:,None]-group[None,:],axis=2))>tolerance:
            raise ValueError('Transitive merge exceeds tolerance')
    faces=inverse[mesh.faces]
    if np.any((faces[:,0]==faces[:,1])|(faces[:,1]==faces[:,2])|(faces[:,0]==faces[:,2])):
        raise ValueError('Merge would collapse a face')
    if len(np.unique(np.sort(faces,axis=1),axis=0))!=len(faces):
        raise ValueError('Merge would duplicate faces')
    result=trimesh.Trimesh(vertices=vertices[used],faces=faces,
                          vertex_colors=mesh.visual.vertex_colors[used],process=False)
    displacement=float(np.linalg.norm(vertices-result.vertices[inverse],axis=1).max())
    assert displacement<=tolerance and len(result.faces)==len(mesh.faces)
    return result,{'tolerance_normalized':tolerance,'merged_vertices':len(vertices)-len(used),
        'max_corresponding_vertex_change':displacement,'faces_added':0,'faces_removed':0}


def self_test():
    box=trimesh.creation.box()
    soup=trimesh.Trimesh(vertices=box.triangles.reshape(-1,3),faces=np.arange(36).reshape(-1,3),process=False)
    repaired,_=weld(soup)
    assert repaired.is_watertight and len(repaired.faces)==12
    triangle=trimesh.Trimesh(vertices=[[0,0,0],[1,0,0],[0,1,0]],faces=[[0,1,2]],process=False)
    repaired,_=weld(triangle)
    assert topology(repaired)['boundary_edges']==3
    for vertices,faces in [([[0,0,0],[1e-8,0,0],[0,1,0]],[[0,1,2]]),
                           ([[0,0,0],[2e-7,0,0],[4e-7,0,0],[0,1,0],[1,0,0]],[[0,3,4]])]:
        try:weld(trimesh.Trimesh(vertices=vertices,faces=faces,process=False))
        except ValueError:pass
        else:raise AssertionError('Unsafe merge accepted')
    print('4 synthetic safety tests passed')


def main():
    import imageio.v2 as imageio
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    out=ROOT/'connectivity_fix_v1';out.mkdir(exist_ok=False)
    reports=[];fixed=[]
    for n in [0,15]:
        source=ROOT/f'object_mesh_frame{n}/predicted_mesh.ply';before=sha(source)
        mesh=trimesh.load(source,process=False);repaired,changes=weld(mesh)
        folder=out/f'frame{n}';folder.mkdir();repaired.export(folder/'predicted_mesh.ply')
        loaded=trimesh.load(folder/'predicted_mesh.ply',process=False)
        assert topology(loaded)==topology(repaired) and sha(source)==before
        reports.append({'frame':n,'input_sha256':before,'output_sha256':sha(folder/'predicted_mesh.ply'),
                        'before':topology(mesh),'after':topology(loaded),'changes':changes})
        fixed.append(loaded)
    fig=plt.figure(figsize=(10,5),dpi=110)
    axes=[fig.add_subplot(1,2,j+1,projection='3d') for j in range(2)];snapshots=[]
    with imageio.get_writer(out/'repaired_shape_comparison.mp4',fps=12,codec='libx264',macro_block_size=1) as writer:
        for i in range(36):
            for ax,mesh,n in zip(axes,fixed,[0,15]):
                ax.clear();colors=np.asarray(mesh.visual.vertex_colors)[mesh.faces].mean(axis=1)/255
                ax.add_collection3d(Poly3DCollection(mesh.triangles,facecolors=colors,linewidths=0))
                center=mesh.bounds.mean(axis=0);half=.62
                ax.set_xlim(center[0]-half,center[0]+half);ax.set_ylim(center[1]-half,center[1]+half);ax.set_zlim(center[2]-half,center[2]+half)
                ax.set_box_aspect((1,1,1));ax.view_init(elev=25,azim=i*10);ax.set_axis_off()
                ax.set_title(f'RGB frame {n}: connectivity repaired\nShape unchanged; unknown physical scale')
            fig.canvas.draw();frame=np.asarray(fig.canvas.buffer_rgba())[:,:,:3].copy();writer.append_data(frame)
            if i in [0,9,18,27]:snapshots.append(frame)
    plt.close(fig)
    imageio.imwrite(out/'shape_comparison.jpg',np.concatenate(snapshots,axis=0))
    with imageio.get_reader(out/'repaired_shape_comparison.mp4') as reader:assert sum(1 for _ in reader)==36
    board=Image.new('RGB',(1500,430),'#14202e');draw=ImageDraw.Draw(board)
    draw.text((25,20),'修复的是数值连接缝，不是杯子外形',font=f(32),fill='white')
    for j,r in enumerate(reports):
        draw.text((25,100+j*100),f'帧{r["frame"]}：断边 {r["before"]["boundary_edges"]} → {r["after"]["boundary_edges"]}；闭合 {r["after"]["watertight"]}；三角面数保持 {r["after"]["faces"]}',font=f(28),fill='white')
        draw.text((25,140+j*100),f'只合并{r["changes"]["merged_vertices"]}个近重合点，最大移动{r["changes"]["max_corresponding_vertex_change"]:.3g}（非米制）',font=f(24),fill='#9bdff3')
    draw.text((25,350),'没有补面、没有网络重跑；压扁、内腔、尺度与真实接触仍未解决。',font=f(26),fill='#ffda92')
    board.save(out/'repair_summary.jpg',quality=92)
    report={'results':reports,'network_rerun':False,'gt_used':False,'decoded_video_frames':36,
        'method':'Euclidean near-vertex merge; tolerance selected after numeric seam diagnosis; no face filling',
        'shape_accuracy_validated':False,'collision_validated':False,'robot_executed':False}
    (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--self-test',action='store_true');args=parser.parse_args()
    if args.self_test:self_test()
    else:main()
