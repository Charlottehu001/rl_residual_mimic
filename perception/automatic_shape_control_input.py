"""Export the automatically ranked view for the existing TripoSR control."""
import json
from pathlib import Path
from perception.triposg_run import sha,validate_rgba

def main():
    root=Path('artifacts/rgb_only/contact_cylinder_v1')
    src=root/'appearance_proposals_v1';manifest=json.loads((src/'manifest.json').read_text())
    assert manifest['gt_used'] is False and manifest['manual_class'] is False
    entry=max(manifest['entries'],key=lambda e:e['similarity'])
    original=src/entry['image'];assert sha(original)==entry['sha256']
    out=root/'automatic_shape_control_input';out.mkdir(exist_ok=False)
    frame=entry['source']['frame'];path=out/f'{frame:06d}_rgba.png';validate_rgba(original).save(path)
    report=dict(gt_inputs_used=False,network_finetuned=False,manual_target_selection=False,manual_class=False,
        uses_future_frames=True,source_clip_manually_selected=True,source_manifest_sha256=sha(src/'manifest.json'),
        selection='highest DINO-similarity proposal from unchanged automatic appearance queue',
        quality_approved=False,frames=[dict(image=f'{frame:06d}.png',source_image=str(original),source_sha256=sha(original),rgba_sha256=sha(path))])
    (out/'report.json').write_text(json.dumps(report,indent=2))

if __name__=='__main__':main()
