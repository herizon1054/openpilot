"""C4 camera input shared by the live worker and parked recording replay."""
import numpy as np

from openpilot.selfdrive.alpamayo.selected.camera import calibrated_image as project_rgb


def calibrated_image(array, camera, geometry, calibration, *, cache_dir):
  if array.ndim == 2:
    import av
    rows, width = array.shape
    if array.dtype != np.uint8 or not rows or rows % 3 or not width or width % 2:
      raise ValueError('Expected a uint8 NV12 frame')
    # On C4, automatic swscale threading can change RGB scanlines between conversions of identical NV12.
    # A C4 snapshot stays mapped and immutable through this synchronous conversion.
    # Borrow both NV12 planes before projecting. Keep the copy for other layouts.
    borrow = getattr(av.VideoFrame, 'from_numpy_buffer', None)
    if borrow is not None and array.shape == (1140, 1344) and array.flags.c_contiguous and not array.flags.writeable:
      frame = borrow(array, format='nv12')
    else:
      frame = av.VideoFrame.from_ndarray(array, format='nv12')
    rgb = frame.to_ndarray(format='rgb24', threads=1)
    array = np.ascontiguousarray(rgb)
  return project_rgb(array, camera, geometry, calibration, cache_dir=cache_dir)
