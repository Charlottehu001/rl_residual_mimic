import ast
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from perception import hot3d_mouse_raw as raw


class RawBoundaryTest(unittest.TestCase):
    def fixture(self, root, size=3, checksum=None):
        path=root/'links.json'
        path.write_text(json.dumps({'sequences':{raw.SEQUENCE:{'main_vrs':{
            'file_size_bytes':size,'sha1sum':checksum or hashlib.sha1(b'abc').hexdigest(),
            'download_url':'https://example.invalid/private-token'}}}}))
        return path

    def test_oversized_rejected_before_network(self):
        with tempfile.TemporaryDirectory() as t:
            p=self.fixture(Path(t),4*1024**3)
            with patch('sys.argv',['raw','--links',str(p)]),patch.object(raw,'ROOT',Path(t)/'out'),patch.object(raw.urllib.request,'urlopen') as net:
                with self.assertRaises(ValueError):raw.main()
                net.assert_not_called()

    def test_existing_corrupt_file_not_overwritten(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);p=self.fixture(root);out=root/'out';out.mkdir();(out/'recording.vrs').write_bytes(b'bad')
            with patch('sys.argv',['raw','--links',str(p)]),patch.object(raw,'ROOT',out),patch.object(raw.urllib.request,'urlopen') as net:
                with self.assertRaises(ValueError):raw.main()
                net.assert_not_called();self.assertEqual((out/'recording.vrs').read_bytes(),b'bad')

    def test_verified_reuse_report_has_no_signed_url(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);p=self.fixture(root);out=root/'out';out.mkdir();(out/'recording.vrs').write_bytes(b'abc')
            with patch('sys.argv',['raw','--links',str(p)]),patch.object(raw,'ROOT',out),patch.object(raw.urllib.request,'urlopen') as net:
                raw.main();net.assert_not_called()
            report=(out/'download_audit.json').read_text();self.assertNotIn('private-token',report)
            self.assertFalse(json.loads(report)['annotation_groups_downloaded'])

    def test_export_provider_calls_allowlist(self):
        allowed={'get_label_from_stream_id','get_timestamps_ns','get_image_data_by_index'}
        for name in ['hot3d_raw_rgb_check.py','hot3d_mouse_input.py']:
            tree=ast.parse((Path('perception')/name).read_text())
            calls={n.func.attr for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
                   and isinstance(n.func.value,ast.Name) and n.func.value.id=='provider'}
            self.assertEqual(calls,allowed)


if __name__=='__main__':unittest.main()
