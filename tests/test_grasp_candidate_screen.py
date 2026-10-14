import io
import tarfile
import unittest

from PIL import Image

from perception.grasp_candidate_screen import allowed, decode


class CandidateRGBBoundaryTest(unittest.TestCase):
    def test_hot3d_allowlist(self):
        self.assertTrue(allowed('000003.image_214-1.jpg', 'hot3d'))
        for name in ['000003.hands.json','000003.cameras.json','obj_000029.glb',
                     '../000003.image_214-1.jpg','000003.image_1201-1.jpg']:
            self.assertFalse(allowed(name,'hot3d'))

    def test_oakink_single_camera_only(self):
        self.assertTrue(allowed('sequence/104422070969/000012.png','oakink2'))
        for name in ['sequence/104422070088/000012.png',
                     'sequence/104422070969/cameras.json',
                     'sequence/104422070969/../000012.png',
                     '../104422070969/000012.png',
                     'sequence/104422070969/depth.npy']:
            self.assertFalse(allowed(name,'oakink2'))

    def test_forbidden_payload_never_read(self):
        class ForbiddenArchive:
            def extractfile(self, member):
                raise AssertionError('Forbidden payload read')
        for name in ['000000.hands.json','obj_000030.glb']:
            with self.assertRaises(ValueError):
                decode(ForbiddenArchive(),tarfile.TarInfo(name),'hot3d')
        link=tarfile.TarInfo('000000.image_214-1.jpg');link.type=tarfile.SYMTYPE
        with self.assertRaises(ValueError):
            decode(ForbiddenArchive(),link,'hot3d')

    def test_valid_image_rotation_and_digest(self):
        payload=io.BytesIO();Image.new('RGB',(8,4),'red').save(payload,format='JPEG')
        member=tarfile.TarInfo('000000.image_214-1.jpg')
        class Archive:
            def extractfile(self, _):
                return io.BytesIO(payload.getvalue())
        image,digest=decode(Archive(),member,'hot3d')
        self.assertEqual(image.size,(480,960))
        self.assertEqual(len(digest),64)


if __name__=='__main__':
    unittest.main()
