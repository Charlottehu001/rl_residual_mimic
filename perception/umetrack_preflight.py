"""Load official UmeTrack weights without opening any dataset annotations."""
import argparse,hashlib,json,subprocess,sys
from pathlib import Path
import torch
from PIL import Image,ImageDraw,ImageFont

SOURCE=Path('tools/UmeTrack').resolve()
OUT=Path('artifacts/umetrack_teaching/preflight_v1')
EXPECTED_COMMIT='e263ec0844abf73457468a050a75853444d33d69'
EXPECTED_WEIGHT_SHA256='72eab0ea2c5c4518188ede4cf62e98f62eb1e4ef13628c0f20ad3fc56d1bf18d'

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT,help='New output directory; never overwrites prior evidence.')
    args=parser.parse_args()
    out=args.out.resolve()
    root=Path('artifacts/umetrack_teaching').resolve()
    if not out.is_relative_to(root) or out==root:
        parser.error('--out must be a subdirectory of artifacts/umetrack_teaching')
    torch.set_num_threads(4)
    commit=subprocess.check_output(['git','-C',str(SOURCE),'rev-parse','HEAD'],text=True).strip()
    weight=SOURCE/'pretrained_models/pretrained_weights.torch'
    weight_sha256=hashlib.sha256(weight.read_bytes()).hexdigest()
    if commit!=EXPECTED_COMMIT or weight_sha256!=EXPECTED_WEIGHT_SHA256:
        raise RuntimeError('Official code revision or checkpoint differs from the frozen teaching protocol')
    if subprocess.check_output(['git','-C',str(SOURCE),'status','--porcelain','--untracked-files=no'],text=True).strip():
        raise RuntimeError('Official tracked source has local modifications')
    out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(SOURCE))
    from lib.models.model_loader import load_pretrained_model
    weight=SOURCE/'pretrained_models/pretrained_weights.torch'
    state=torch.load(weight,map_location='cpu',weights_only=True)
    model=load_pretrained_model(str(weight)).cpu().eval().requires_grad_(False)
    actual=model.state_dict()
    assert set(state)==set(actual)
    assert all(torch.equal(state[k].cpu(),actual[k].cpu()) for k in state)
    result=dict(code_commit=subprocess.check_output(['git','-C',str(SOURCE),'rev-parse','HEAD'],text=True).strip(),
                commit_date=subprocess.check_output(['git','-C',str(SOURCE),'show','-s','--format=%cI','HEAD'],text=True).strip(),
                weight_sha256=hashlib.sha256(weight.read_bytes()).hexdigest(),weight_bytes=weight.stat().st_size,
                state_tensors=len(state),parameter_count=sum(p.numel() for p in model.parameters()),
                input_size=list(model.getInputImageSizes()),torch_version=torch.__version__,strict_load_pass=True,
                all_loaded_tensors_equal=True,dataset_annotation_files_read=False,model_inference_run=False,
                hot3d_paper_checkpoint_verified=False,
                conclusion='Public checkpoint is in a 2023 commit; cannot identify it as the HOT3D-trained checkpoints of the later HOT3D paper.',
                license='CC-BY-NC-4.0',
                teaching_exception_authorized=True,
                authorization_reference='docs/umetrack_teaching_protocol_2026-09-25.md',
                next_step='Freeze clip and frames; present source images and GT-derived crops before inference.')
    (out/'report.json').write_text(json.dumps(result,indent=2))
    font=ImageFont.truetype('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',26)
    board=Image.new('RGB',(1350,510),'#142331');d=ImageDraw.Draw(board)
    lines=['UmeTrack 实际加载检查（不是预测图，也不是精度结果）',
           f'官方代码：{result["code_commit"][:12]}；提交日期：{result["commit_date"][:10]}',
           f'官方权重：{result["weight_bytes"]:,} 字节；参数数量：{result["parameter_count"]:,}',
           f'已完整加载 {len(state)} 个状态张量，并逐项确认数值一致',
           f'图像接口：{result["input_size"]} 灰度手部裁剪；已知骨架分支可单/双视角',
           '未知手大小分支要求双视角；官方评估裁剪使用真实手姿态',
           '本步未读数据集标注、未运行图像推理；不是 HOT3D 论文成绩复现',
           '下一步：明确独立教学实验输入，再展示原图 → 裁剪 → 预测 → 评分']
    for i,line in enumerate(lines):d.text((25,22+i*59),line,font=font,fill='#ffdf91' if i in [0,6] else 'white')
    board.save(out/'loaded.jpg',quality=94)
    print(json.dumps(result))

if __name__=='__main__':main()
