import numpy as np
import pytest
from PIL import Image
from perception.triposg_run import validate_rgba,sha

def test_no_implicit_rgb_background_removal(tmp_path):
    p=tmp_path/'rgb.png';Image.new('RGB',(20,20),'white').save(p)
    with pytest.raises(ValueError,match='explicit alpha'):validate_rgba(p)

@pytest.mark.parametrize('alpha',[0,255])
def test_reject_empty_or_opaque_alpha(tmp_path,alpha):
    p=tmp_path/'rgba.png';Image.new('RGBA',(20,20),(128,100,80,alpha)).save(p)
    with pytest.raises(ValueError,match='Invalid alpha'):validate_rgba(p)

def test_explicit_mask_is_not_replaced(tmp_path):
    a=np.zeros((20,20,4),np.uint8);a[5:15,5:15]=[125,120,60,255]
    p=tmp_path/'predicted.png';Image.fromarray(a).save(p);before=sha(p)
    np.testing.assert_array_equal(np.asarray(validate_rgba(p)),a)
    assert sha(p)==before

def test_small_foreground_rejected(tmp_path):
    a=np.zeros((100,100,4),np.uint8);a[:2,:2]=255
    p=tmp_path/'fragment.png';Image.fromarray(a).save(p)
    with pytest.raises(ValueError):validate_rgba(p)

def test_modified_image_hash_changes(tmp_path):
    p=tmp_path/'image.png';im=Image.new('RGBA',(20,20));im.save(p);before=sha(p)
    im.putpixel((0,0),(1,0,0,255));im.save(p)
    assert sha(p)!=before

def test_blocked_triposg_never_runs():
    from perception.triposg_run import main
    with pytest.raises(RuntimeError,match='execution suspended'):main()
