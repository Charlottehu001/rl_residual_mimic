import io
import tarfile
import unittest
from PIL import Image
from perception.rgb_input import read_rgb_member


class RGBBoundaryTest(unittest.TestCase):
    def test_rejects_annotations_meshes_and_traversal(self):
        class ForbiddenArchive:
            def getmember(self, name):
                raise AssertionError('Forbidden payload access was attempted')
        for name in ['000055.hands.json','000055.objects.json','000055.cameras.json',
                     'obj_000030.glb','../000000.image_214-1.jpg','000000.image_1201-1.jpg']:
            with self.subTest(name=name),self.assertRaises(ValueError):
                read_rgb_member(ForbiddenArchive(),name)

    def test_image_and_symlink(self):
        payload=io.BytesIO();Image.new('RGB',(4,4),'red').save(payload,format='JPEG')
        buffer=io.BytesIO()
        with tarfile.open(fileobj=buffer,mode='w') as out:
            item=tarfile.TarInfo('000000.image_214-1.jpg');item.size=len(payload.getvalue())
            out.addfile(item,io.BytesIO(payload.getvalue()))
            link=tarfile.TarInfo('000001.image_214-1.jpg');link.type=tarfile.SYMTYPE;link.linkname='secret.json';out.addfile(link)
        buffer.seek(0)
        with tarfile.open(fileobj=buffer) as archive:
            im,digest=read_rgb_member(archive,'000000.image_214-1.jpg')
            self.assertEqual(im.size,(4,4));self.assertEqual(len(digest),64)
            with self.assertRaises(ValueError):read_rgb_member(archive,'000001.image_214-1.jpg')


if __name__=='__main__':unittest.main()
