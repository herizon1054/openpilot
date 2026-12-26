"""Pinned C4 dual-front Alpamayo projection. The shared checkpoint always stays immutable.

dp - TonyBinheWu's r1 and r2 fine-tunes (sunnypilot carrot-wip). Both use the lat2v base install and add a few KB:
r1 replaces the acceleration row of the action projection, r2 adds a learned longitudinal correction on top of r1.
"""
import hashlib
import io
import zipfile

from dragonpilot.selfdrive.modeld.big_model import store
from openpilot.selfdrive.alpamayo import install

TAG = 'alpamayo-2-edge-c4-r1'
R2_TAG = 'alpamayo-2-edge-c4-r2'
R2_SIZE = 8884
R2_SHA256 = 'dea7a67501805d0f458764a64d83d2ed8e11f1c4057aeba6a852bf973ebd75f5'
R2_KERNEL = '0819f2e44e55ef274838ee491b741d84bf22a7f1dbe52a54ee27e0be9d4f6d19'
SIZE = 4405
SHA256 = 'f375483216477cfd4e449dc34663f99738dde97ddbeb2551eeb2b5dcbe400b94'
BASE = '0945a7197441d232064849a7b2cefc5114f57d3bf6a5fa8a6c0478f35a3e646c'
ORIGINAL = '563aab19038a3dfdb48abd94b633b36625f8f8b7c0244eaeb05cdea73b1872bb'
TUNED = '466ca2e8b93a480c47ecc6fcd3b3ab9c33603144ee8623d566e65e5a97cb134b'
WEIGHT = 'expert.action_out_proj.weight'


def release(key):
  if key == store.ALPAMAYO_R2:
    return R2_TAG, R2_SIZE, R2_SHA256
  if key == store.ALPAMAYO_R1:
    return TAG, SIZE, SHA256
  raise ValueError('Unknown Alpamayo C4 release')


def digest(key):
  return release(key)[2]


def path(key=store.ALPAMAYO_R1):
  return install.ROOT / 'models' / (release(key)[0] + '.zip')


def payload(key):
  _, size, sha = release(key)
  with path(key).open('rb') as stream:
    data = stream.read(size + 1)
  if len(data) != size or hashlib.sha256(data).hexdigest() != sha:
    raise ValueError('Alpamayo C4 release checksum mismatch')
  with zipfile.ZipFile(io.BytesIO(data)) as package:
    row = package.read('accel.bf16')
    if len(row) != 1024:
      raise ValueError('Invalid C4 projection length')
    if key == store.ALPAMAYO_R2:
      params, binary = package.read('refine.f32'), package.read('longitudinal.elf')
      if len(params) != 12 or not binary.startswith(b'\x7fELF') or hashlib.sha256(binary).hexdigest() != R2_KERNEL:
        raise ValueError('Invalid C4 R2 native head')
      return row, (params, binary)
    return row, None


def ready(key=store.ALPAMAYO_R1):
  try:
    payload(key)
    return True
  except (OSError, ValueError, zipfile.BadZipFile, KeyError):
    return False


def install_head(key):
  tag, size, sha = release(key)
  install.download(f'https://github.com/TonyBinheWu/sunnypilot/releases/download/{tag}/{tag}.zip', path(key), sha, size, tag)


def projection(original, row):
  if len(original) != 2048 or hashlib.sha256(original).hexdigest() != ORIGINAL:
    raise ValueError('Unexpected base action projection')
  result = row + original[1024:]
  if hashlib.sha256(result).hexdigest() != TUNED:
    raise ValueError('Unexpected tuned action projection')
  return result


def bind(adapter, key=store.ALPAMAYO_R1):
  """Bind before first graph replay. Cached JIT buffers resolve through model.weights by name."""
  import numpy as np
  from tinygrad import dtypes
  from openpilot.selfdrive.alpamayo.selected.transport import download, upload

  def read(tensor):
    if tensor.shape != (2, 512) or tensor.dtype != dtypes.bfloat16:
      raise ValueError('Unexpected Alpamayo action projection layout')
    values = np.asarray(download(tensor.float()), dtype='<f4')
    return (values.view('<u4') >> 16).astype('<u2').tobytes()

  manifest = adapter.manifest
  if (manifest['arch'] != 'gfx1200' or manifest['fp8_weights_sha256'] != BASE or manifest['diffusion_steps'] != 2
      or manifest['images'] != 10 or manifest['front_fov_degrees'] != [120, 30]):
    raise ValueError('Incompatible C4 Alpamayo runtime')
  weights = adapter.runtime.model.weights
  row, refinement = payload(key)
  raw = projection(read(weights[WEIGHT]), row)
  values = (np.frombuffer(raw, dtype='<u2').astype('<u4') << 16).view('<f4').reshape(2, 512)
  candidate = upload(values, dtypes.bfloat16)
  if read(candidate) != raw:
    raise ValueError('Alpamayo C4 GPU projection readback mismatch')
  weights[WEIGHT] = candidate
  if refinement is not None:
    from openpilot.selfdrive.alpamayo.edge_longitudinal import action_space
    adapter.runtime.action_space = action_space(adapter.runtime, *refinement)
    manifest['longitudinal_kernel_sha256'] = R2_KERNEL
  manifest.update(selection_id=key, projection_sha256=TUNED, package_sha256=digest(key))
