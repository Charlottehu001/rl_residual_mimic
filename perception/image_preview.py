"""Print a compact preview of an existing real result, for tool display."""
import argparse,base64,io
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('path');a=p.parse_args()
im=Image.open(a.path).convert('RGB');im.thumbnail((1200,850))
b=io.BytesIO();im.save(b,format='JPEG',quality=83);print(base64.b64encode(b.getvalue()).decode())
