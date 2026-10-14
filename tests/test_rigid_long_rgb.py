import io
import unittest
from unittest.mock import patch
from perception.rigid_long_rgb import BoundedVideo


class Response(io.BytesIO):
    status=206
    def __init__(self,data,header):
        super().__init__(data);self.headers={'Content-Range':header}


class RangeReaderTest(unittest.TestCase):
    def reader(self):
        r=BoundedVideo.__new__(BoundedVideo)
        r.url='https://example.invalid/video';r.pos=0;r.size=20;r.cache={};r.block=8;r.downloaded=0
        return r

    def test_exact_reads_seeks_and_cache(self):
        data=bytes(range(20));requests=[]
        def response(request,timeout):
            interval=request.get_header('Range').split('=')[1];a,b=map(int,interval.split('-'))
            requests.append((a,b));return Response(data[a:b+1],f'bytes {a}-{b}/20')
        r=self.reader()
        with patch('urllib.request.urlopen',side_effect=response):
            self.assertEqual(r.read(10),data[:10]);r.seek(5)
            self.assertEqual(r.read(4),data[5:9]);r.seek(-3,2)
            self.assertEqual(r.read(8),data[17:]);self.assertEqual(r.read(1),b'')
        self.assertEqual(requests,[(0,7),(8,15),(16,19)])

    def test_wrong_range_rejected(self):
        r=self.reader()
        with patch('urllib.request.urlopen',side_effect=lambda *a,**k:Response(b'12345678','bytes 8-15/20')):
            with self.assertRaises(RuntimeError):r.read(1)
        self.assertEqual(r.cache,{})

    def test_short_body_rejected(self):
        r=self.reader()
        with patch('urllib.request.urlopen',side_effect=lambda *a,**k:Response(b'1','bytes 0-7/20')):
            with self.assertRaises(RuntimeError):r.read(1)
        self.assertEqual(r.cache,{})

    def test_budget_before_request(self):
        r=self.reader();r.downloaded=512*1024**2
        with patch('urllib.request.urlopen') as network:
            with self.assertRaises(RuntimeError):r.read(1)
            network.assert_not_called()


if __name__=='__main__':unittest.main()
