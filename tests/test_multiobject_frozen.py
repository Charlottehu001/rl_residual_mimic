import json
from pathlib import Path
import pytest
from perception import multiobject_frozen as m
from perception.grasp_candidate_screen import allowed

def test_only_rgb_archive_payloads():
    assert allowed('000001.image_214-1.jpg','hot3d')
    for name in ['000001.hand_poses.json','000001.camera.json','../000001.image_214-1.jpg','/000001.image_214-1.jpg','object.ply']:
        assert not allowed(name,'hot3d')

def test_protocol_mutation_rejected(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'ROOT',tmp_path)
    source=tmp_path/'example.py';source.write_text('frozen source')
    p=tmp_path/'protocol.json';p.write_text(json.dumps(dict(clips=m.CLIPS,gt_used=False,source_code_hashes={str(source):m.sha(source)})))
    (tmp_path/'protocol.sha256').write_text(m.sha(p))
    assert m.check()['gt_used'] is False
    p.write_text(json.dumps(dict(clips=m.CLIPS,gt_used=True)))
    with pytest.raises(ValueError):m.check()

def test_inference_source_mutation_rejected(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'ROOT',tmp_path)
    source=tmp_path/'example.py';source.write_text('frozen source')
    p=tmp_path/'protocol.json';p.write_text(json.dumps(dict(clips=m.CLIPS,gt_used=False,source_code_hashes={str(source):m.sha(source)})))
    (tmp_path/'protocol.sha256').write_text(m.sha(p))
    m.check()
    source.write_text('changed after viewing test outputs')
    with pytest.raises(ValueError,match='Frozen inference source changed'):m.check()

def test_frozen_configuration_not_test_fitted():
    d=m.check()
    assert len(set(d['clips']))==6
    assert not d['network_training'] and not d['network_finetuning']
    assert not d['test_specific_parameter_selection']
    for path,h in d['source_code_hashes'].items():assert m.sha(path)==h

def test_all_rgb_hashes_and_no_symlinks():
    for clip in m.CLIPS:
        root=m.ROOT/clip/'input';d=json.loads((root/'rgb_manifest.json').read_text())
        assert d['annotation_payloads_read'] is False and len(d['frames'])==150
        for i,row in enumerate(d['frames']):
            assert row['image']==f'{i:06d}.png'
            p=root/row['image'];assert not p.is_symlink() and m.sha(p)==row['input_sha256']
