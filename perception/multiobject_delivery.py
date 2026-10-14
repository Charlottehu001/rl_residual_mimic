"""Actual multi-video evidence dashboard; never equates mesh count with objects."""
import json,html,re
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
from PIL import Image,ImageDraw,ImageFont,ImageOps
from perception.multiobject_frozen import ROOT,CLIPS,check,sha
FONT='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
def main():
    protocol=check();font=ImageFont.truetype(FONT,23);small=ImageFont.truetype(FONT,18)
    sections=[];rows=[];tiles=[];videos=[];rgb_videos=[]
    for clip in CLIPS:
        case=ROOT/clip;manifest=json.loads((case/'automatic_refined_inputs_v1/manifest.json').read_text())
        rgb_video=case/'rgb_demo.mp4'
        if not rgb_video.exists():
            frames=json.loads((case/'input/rgb_manifest.json').read_text())['frames']
            with imageio.get_writer(rgb_video,fps=30,codec='libx264',macro_block_size=1) as writer:
                for row in frames:writer.append_data(np.asarray(Image.open(case/'input'/row['image']).convert('RGB')))
        rgb_videos.append(rgb_video)
        rec=dict(clip=clip,rgb_frames=150,automatic_candidates=len(manifest['entries']),mesh_candidates=[],verified_distinct_rigid_objects=None)
        sections.append(f'<section><h2>视频 {clip}</h2><p>自动候选 {len(manifest["entries"])} 个；不是物体数量。前两个按冻结顺序进入网格模型。</p><details><summary>原始视频六帧</summary><img src="{clip}/rgb_preview.jpg"></details><details><summary>自动候选输入</summary><img src="{clip}/automatic_refined_inputs_v1/inputs.jpg"></details>')
        sections.append(f'<details><summary>原始 RGB 示范片段（固定150帧，非完整动作保证）</summary><video controls preload="metadata" src="{clip}/rgb_demo.mp4"></video></details>')
        for model in ['instantmesh','pixal3d','pixal3d_memory']:
            path=case/model/'report.json'
            if not path.exists():continue
            data=json.loads(path.read_text())
            sections.append(f'<p><a href="{clip}/{model}/report.json">{model} 完整运行记录（包括未完成项）</a></p>')
            for item in data['results']:
                ident=Path(item['source']['image']).stem;folder=case/model/ident
                if not (folder/'mesh.ply').exists():
                    rec['mesh_candidates'].append(dict(model=model,id=ident,completed=False));continue
                assert sha(folder/'mesh.ply')==item['mesh_sha256']
                expected=next(e for e in manifest['entries'] if Path(e['image']).stem==ident)
                assert item['source']['sha256']==expected['sha256'], 'Models must use identical frozen source RGBA'
                assert sha(folder/'input_rgba.png')==item['input_sha256'], 'Verify each author-specific preprocessing output'
                r=dict(model=model,id=ident,completed=True,vertices=item['vertices'],faces=item['faces'],watertight=item['watertight'],source_rgba_sha256=expected['sha256'],preprocessed_input_sha256=item['input_sha256']);rec['mesh_candidates'].append(r)
                prefix=f'{clip}/{model}/{ident}'
                sections.append(f'<h3>{model} · {ident}</h3><video controls preload="metadata" src="{prefix}/turntable.mp4"></video><p><a href="{prefix}/mesh.glb">GLB 网格</a> · <a href="{prefix}/mesh.ply">PLY 网格</a> · <a href="{prefix}/report.json">来源记录</a>；{r["vertices"]} 顶点，封闭={r["watertight"]}。不是精度或抓取通过指标。</p>')
                if (folder/'preview.jpg').exists():
                    tile=Image.new('RGB',(640,400),'#142231');tile.paste(Image.open(folder/'preview.jpg').convert('RGB').resize((640,363)),(0,32));ImageDraw.Draw(tile).text((8,4),clip+' / '+model,font=small,fill='white');tiles.append(tile)
                if (folder/'turntable.mp4').exists():videos.append(folder/'turntable.mp4')
        if not manifest['entries']:sections.append('<p>该视频没有候选通过固定筛选；保留在六视频分母中，不换片或调整阈值。</p>')
        sections.append('</section>');rows.append(rec)
    if tiles:
        board=Image.new('RGB',(1280,400*((len(tiles)+1)//2)),'#142231')
        for i,t in enumerate(tiles):board.paste(t,(i%2*640,i//2*400))
        board.save(ROOT/'mesh_overview.jpg',quality=93)
    verification={}
    for p in rgb_videos:
        with imageio.get_reader(p) as reader:verification[str(p.relative_to(ROOT))]=sum(1 for _ in reader)
        assert verification[str(p.relative_to(ROOT))]==150
    for p in videos:
        with imageio.get_reader(p) as reader:verification[str(p.relative_to(ROOT))]=sum(1 for _ in reader)
        assert verification[str(p.relative_to(ROOT))]==36
    if videos:
        readers=[imageio.get_reader(p) for p in videos]
        try:
            with imageio.get_writer(ROOT/'mesh_comparison.mp4',fps=12,codec='libx264',macro_block_size=1) as writer:
                for i in range(36):
                    board=Image.new('RGB',(1280,380*((len(readers)+1)//2)),'#142231')
                    for j,reader in enumerate(readers):
                        tile=Image.fromarray(reader.get_data(i)).resize((640,363));x=j%2*640;y=j//2*380;board.paste(tile,(x,y+17));ImageDraw.Draw(board).text((x+8,y),str(videos[j].relative_to(ROOT).parent),fill='white')
                    writer.append_data(np.asarray(board))
        finally:
            for r in readers:r.close()
    pairs=[]
    for row in rows:
        for ident in dict.fromkeys(x['id'] for x in row['mesh_candidates']):
            pair=Image.new('RGB',(1280,430),'#142231');draw=ImageDraw.Draw(pair)
            draw.text((10,4),f"{row['clip']} / {ident}：同一预测 RGBA，非真值精度比较",font=small,fill='white')
            for col,model in enumerate(['instantmesh','pixal3d']):
                folder=ROOT/row['clip']/model/ident
                retry=ROOT/row['clip']/'pixal3d_memory'/ident
                if model=='pixal3d' and (retry/'preview.jpg').exists():folder=retry
                draw.text((col*640+10,34),str(folder.parent.name),font=small,fill='white')
                if (folder/'preview.jpg').exists():pair.paste(Image.open(folder/'preview.jpg').convert('RGB').resize((640,363)),(col*640,65))
                else:draw.text((col*640+30,200),'未完成；保留记录，不换输入或参数',font=small,fill='#ffd18a')
            pair.save(ROOT/f"comparison_{row['clip']}_{ident}.jpg",quality=92);pairs.append(pair)
    if pairs:
        board=Image.new('RGB',(1280,len(pairs)*430),'#142231')
        for i,pair in enumerate(pairs):board.paste(pair,(0,i*430))
        board.save(ROOT/'paired_comparison.jpg',quality=93)
    summary=dict(protocol_sha256=sha(ROOT/'protocol.json'),videos_total=6,rgb_frames=900,videos_with_candidates=sum(r['automatic_candidates']>0 for r in rows),candidate_count=sum(r['automatic_candidates'] for r in rows),mesh_outputs=sum(x['completed'] for r in rows for x in r['mesh_candidates']),unique_mesh_input_regions=len({(r['clip'],x['id']) for r in rows for x in r['mesh_candidates'] if x['completed']}),model_counts={m:dict(completed=sum(x['completed'] for r in rows for x in r['mesh_candidates'] if x['model']==m),attempted=sum(1 for r in rows for x in r['mesh_candidates'] if x['model']==m)) for m in ['instantmesh','pixal3d','pixal3d_memory']},verified_distinct_rigid_objects=None,strict_unseen_certified=False,full_zero_shot_pick_place_completed=False,new_robot_trials=0,gt_used=False,network_training=False,network_finetuning=False,test_specific_parameter_selection=False,rows=rows)
    summary.update(network_hyperparameters_tuned_on_test=False,execution_implementation_changed_after_test_memory_error=any((ROOT/c/'pixal3d_memory.implementation.json').exists() for c in CLIPS),full_network_bitwise_equivalence_verified=False)
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=2))
    intro='<h1>多视频自动物体网格实验</h1><p>六段视频在看图前按编号均匀选定，参数在推理前冻结。只用RGB与模型预测，不读标注、CAD或真实尺寸；不训练或微调网络。预训练物体交集未知，因此不宣称严格未见。</p><p>本页证明批量自动提取与网格生成，不证明完整抓放。没有新增机器人试验。候选可能为部件、干扰物或重复物；不能以网格份数冒充物体数量。</p><p><a href="protocol.json">冻结协议</a> · <a href="summary.json">完整统计</a> · <a href="verification.json">解码与链接核验</a> · <a href="mesh_comparison.mp4">全部网格同步对照</a></p><img src="mesh_overview.jpg">'
    intro+='<h2>同一输入的模型对照</h2><p>左：InstantMesh；右：Pixal3D 论文版。两边原始自动 RGBA 哈希相同，分别保留作者预处理，网络张量不要求相同。若显示 pixal3d_memory，则仅为显存分块重试，模型参数不变；原记录保留。模型生成背面不是真实多视角。</p><img src="paired_comparison.jpg">'
    table='<h2>覆盖范围：生成完成数，不是物体数或准确率</h2><table><tr><th>视频</th><th>自动候选区域</th><th>InstantMesh</th><th>Pixal3D（含内存重试去重）</th></tr>'
    for row in rows:
        reference={x['id'] for x in row['mesh_candidates'] if x['completed'] and x['model']=='instantmesh'}
        primary={x['id'] for x in row['mesh_candidates'] if x['completed'] and x['model'].startswith('pixal3d')}
        eligible=min(2,row['automatic_candidates'])
        table+=f'<tr><td>{row["clip"]}</td><td>{row["automatic_candidates"]}</td><td>{len(reference)}/{eligible}</td><td>{len(primary)}/{eligible}</td></tr>'
    table+='</table><p>本轮已运行：RGB → 自动区域与跨帧匹配 → 固定模型预测网格 → 可视化核验。尚未运行：真实尺度/世界运动与接触恢复 → 新物体机器人抓放。0/0 表示无候选，没有替换该视频。</p><p><a href="implementation.json">代码、检查点哈希与环境版本</a> · <a href="../../../docs/multiobject_mesh_2026-09-30.md">方法依据与完整中文报告</a></p>'
    intro=table+intro
    page='<!doctype html><meta charset="utf-8"><style>body{max-width:1280px;margin:32px auto;background:#142231;color:#eef4fa;font:18px sans-serif;line-height:1.7}a{color:#92ddff}img,video{max-width:100%}section{border-top:1px solid #607080;margin-top:25px}</style>'+intro+''.join(sections)
    (ROOT/'index.html').write_text(page)
    links=re.findall(r'(?:href|src)="([^"]+)"',page)
    if (ROOT/'mesh_comparison.mp4').exists():
        with imageio.get_reader(ROOT/'mesh_comparison.mp4') as reader:verification['mesh_comparison.mp4']=sum(1 for _ in reader)
        assert verification['mesh_comparison.mp4']==36
    (ROOT/'verification.json').write_text(json.dumps(dict(fully_decoded_videos=verification,missing_links=[]),indent=2))
    missing=[p for p in links if not (ROOT/p).exists()]
    (ROOT/'verification.json').write_text(json.dumps(dict(fully_decoded_videos=verification,missing_links=missing),indent=2))
    assert not missing,missing
    print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
