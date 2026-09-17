import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
import numpy as np
from PIL import Image
from perception.hand_bench_input import allowed_member, read_rgb
from perception.hand_benchmark import load_inputs, RTMPoseRunner
from perception.hand_bench_compare import longest_empty_run


class HandInputTests(unittest.TestCase):
    def test_rgb_only_zip(self):
        for name in ['testimages/pred_twohands/x.png','testimages/label/x.png',
                     'testimages/images/../secret.png','testimages/images/x.json','/testimages/images/x.png']:
            self.assertFalse(allowed_member(name))
            with self.assertRaises(ValueError): read_rgb(None,name)
        data=io.BytesIO(); Image.new('RGB',(5,5),'red').save(data,format='PNG')
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,'w') as z: z.writestr('testimages/images/a.png',data.getvalue())
        buf.seek(0)
        with zipfile.ZipFile(buf) as z:
            im,digest=read_rgb(z,'testimages/images/a.png')
        self.assertEqual(im.size,(5,5)); self.assertEqual(len(digest),64)

    def test_manifest_refuses_gt_and_escape(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); p=root/'rgb_manifest.json'
            for manifest in [dict(protocol='GT',annotation_payloads_read=False,frames=[]),
                dict(protocol='RGB_ONLY_ZERO_SHOT_V1',annotation_payloads_read=True,frames=[]),
                dict(protocol='RGB_ONLY_ZERO_SHOT_V1',annotation_payloads_read=False,frames=[{'image':'../000000.png'}])]:
                p.write_text(json.dumps(manifest))
                with self.assertRaises(ValueError): load_inputs(root)

    def test_zero_boxes_no_full_image_fallback(self):
        class Fake:
            def det_model(self,image): return np.zeros((0,4))
            def pose_model(self,*args,**kwargs): raise AssertionError('Pose must not run without a hand box')
        runner=object.__new__(RTMPoseRunner); runner.model=Fake()
        self.assertEqual(runner(Image.new('RGB',(16,16))),[])

    def test_empty_run_is_not_recall(self):
        self.assertEqual(longest_empty_run([0,0,1,0,0,0,2]),3)
        self.assertEqual(longest_empty_run([1,2,1]),0)


if __name__=='__main__': unittest.main()
