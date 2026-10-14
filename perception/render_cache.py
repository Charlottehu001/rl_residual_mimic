"""Reuse offscreen contexts only; no changes to geometry/cameras; GPU rasterization can differ by one8-bit level."""
import atexit

def enable():
 import pyrender
 if getattr(pyrender,'_rgb_context_cache',None) is not None:return
 original=pyrender.OffscreenRenderer;cache={};pyrender._rgb_context_cache=cache
 class Cached:
  def __new__(cls,viewport_width,viewport_height,point_size=1.0):
   key=(viewport_width,viewport_height,point_size)
   if key not in cache:
    r=original(viewport_width,viewport_height,point_size)
    real_delete=r.delete;r.delete=lambda:None
    cache[key]=(r,real_delete)
   return cache[key][0]
 pyrender.OffscreenRenderer=Cached
 def close():
  for _,destroy in cache.values():
   try:destroy()
   except Exception:pass
 atexit.register(close)
