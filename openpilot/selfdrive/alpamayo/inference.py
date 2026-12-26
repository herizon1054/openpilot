"""Source revisions and device requirements for the isolated Alpamayo runtime."""
from functools import partial
import contextlib
from contextvars import ContextVar
import hashlib
import os
from pathlib import Path
import subprocess
import sys

TINYGRAD_REVISION = '89846dcfb383a98ee01cfec3bba440ae7dcf9b1e'
NVIDIA_REVISION = '02f55a7aeabc1a2b9f7a80445c08e40bddc89f5e'
WEIGHT_CHUNK_BYTES = 4 << 20
VERIFY_BATCH_BYTES = 128 << 20
HASH_BLOCK_WORDS = (1 << 20) // 4


_startup_record = ContextVar('alpamayo_startup_record', default=None)


@contextlib.contextmanager
def startup_progress(record):
  token = _startup_record.set(record)
  try:
    yield
  finally:
    _startup_record.reset(token)


def trim_startup_heap():
  """Return free native heap pages during startup, before live inference begins."""
  if sys.platform == 'linux':
    import ctypes
    with contextlib.suppress(AttributeError, OSError):
      trim = ctypes.CDLL(None).malloc_trim
      trim.argtypes = (ctypes.c_size_t,)
      trim.restype = ctypes.c_int
      trim(0)


class ResourceShortage(RuntimeError):
  def __init__(self, resource, available, required):
    self.snapshot = dict(resource=resource, available_bytes=available, required_bytes=required)
    super().__init__(f'{resource} reserve: {available} bytes available, {required} required')


def check_llvm():
  import ctypes
  from tinygrad.runtime.autogen import llvm
  major, minor, patch = (ctypes.c_uint32() for _ in range(3))
  llvm.LLVMGetVersion(ctypes.byref(major), ctypes.byref(minor), ctypes.byref(patch))
  if major.value != 22:
    raise RuntimeError(f'Selected arithmetic requires LLVM22; found {major.value}')


def chestnut_vram(device):
  if device.arch != 'gfx1200' or str(device.renderer.target) != 'USB+AMD:LLVM:gfx1200':
    raise ValueError('Selected inference requires USB+AMD:LLVM:gfx1200')
  # The pinned AM driver reads RCC_CONFIG_MEMSIZE in MiB, before subtracting its allocator reserve.
  reported = getattr(device.iface.dev_impl, 'vram_size', None)
  if type(reported) is not int or reported <= 0 or reported % (1 << 20):
    raise ValueError(f'Invalid gfx1200 Chestnut VRAM reading from RCC_CONFIG_MEMSIZE: {reported!r} bytes')
  # Mesa's ac_gpu_info.c::fix_vram_size rounds firmware-reported VRAM up to a 256 MiB boundary.
  granularity = 256 << 20
  nominal = ((reported + granularity - 1) // granularity) * granularity
  if nominal not in (8 << 30, 16 << 30):
    raise ValueError(f'gfx1200 Chestnut reported {reported} bytes ({reported >> 20} MiB) of VRAM. lat2v supports 8 or 16 GiB cards.')
  return reported, nominal


def sha(path):
  with Path(path).open('rb') as stream:
    return hashlib.file_digest(stream, 'sha256').hexdigest()


def _copy_weight_chunks(source, nbytes, copy, synchronize):
  # Keep a single staging allocation alive until the DMA using it has completed. No read-ahead
  # worker or second buffer competes with the tokenizer and the onroad processes for host RAM.
  chunk = memoryview(bytearray(min(WEIGHT_CHUNK_BYTES, nbytes)))
  offset = 0
  while offset < nbytes:
    count = source.readinto(chunk[:min(len(chunk), nbytes-offset)])
    if not count:
      raise ValueError('FP8 weight size differs')
    copy(offset, chunk[:count])
    synchronize()
    offset += count
  if source.read(1):
    raise ValueError('FP8 weight size differs')


def _verify_weight_batches(weights, storage, nbytes, proofs, tail):
  """Bound host digest staging, preserving the selected GPU kernel and the final byte comparison."""
  group = weights._LEAF * weights._LANES
  batch = VERIFY_BATCH_BYTES // group * group
  if batch < group or nbytes < group or len(tail) != nbytes % group:
    raise ValueError('Invalid FP8 verification geometry')
  if nbytes <= batch:
    return weights._verify_storage(storage, nbytes, proofs, tail)
  # Each lane hashes one independent leaf. The last group may include an unaligned tail.
  aligned = nbytes - len(tail)
  if len(proofs) < aligned // weights._LEAF * 32:
    raise ValueError('Stored leaf proofs are incomplete')
  for offset in range(0, aligned, batch):
    end = min(offset + batch, aligned)
    remainder = tail if end == aligned else b''
    size = end - offset + len(remainder)
    expected = proofs[offset // weights._LEAF * 32:end // weights._LEAF * 32]
    weights._verify_storage(storage.view(size, offset).ensure_allocated(), size, expected, remainder)


def _upload_weights(source, nbytes, proofs):
  from tinygrad import Device
  from tinygrad.device import Buffer
  from openpilot.selfdrive.alpamayo.selected import weights
  if nbytes <= 0 or os.fstat(source.fileno()).st_size != nbytes:
    raise ValueError('FP8 weight size differs')
  record = _startup_record.get()
  if record:
    record('uploading_weights')
  storage = Buffer(Device.DEFAULT, nbytes).ensure_allocated()
  def copy(offset, data):
    storage.view(len(data), offset).ensure_allocated().copy_from(Buffer('NPY', len(data), opaque=data))
  _copy_weight_chunks(source, nbytes, copy, Device[storage.device].synchronize)
  # Staging is out of scope before the original GPU leaf digests and remainder comparison allocate their own buffers.
  source.seek(nbytes - nbytes % (weights._LEAF * weights._LANES))
  trim_startup_heap()
  if record:
    record('verifying_weights')
  _verify_weight_batches(weights, storage, nbytes, proofs, source.read())
  if record:
    record('packing_weights')
  trim_startup_heap()
  return storage


def _weight_word_hash(halves, multiplier):
  """Compute the original position-weighted uint32 sum with at most 1 MiB of scratch."""
  import numpy as np
  words = halves[:(len(halves)//2)*2].view(np.uint32)
  mask = (1 << 32) - 1
  weights = np.arange(min(len(words), HASH_BLOCK_WORDS), dtype=np.uint32)
  weights *= np.uint32(multiplier)
  weights += np.uint32(1)
  total = 0
  for start in range(0, len(words), HASH_BLOCK_WORDS):
    chunk = words[start:start+HASH_BLOCK_WORDS]
    # weights[j] is j*m+1. Add start*m to each coefficient to recover its global index.
    total += int(np.dot(chunk, weights[:len(chunk)])) + ((start*multiplier) & mask)*int(chunk.sum(dtype=np.uint32))
  if len(halves) % 2:
    total += int(halves[-1]) * (len(words)*multiplier + 1)  # zero high half of the last word
  return total & mask


def verify_checkout(root, expected):
  revision = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'], text=True).strip()
  if revision != expected:
    raise RuntimeError(f'Alpamayo requires isolated source revision {expected}')
  if subprocess.check_output(['git', '-C', str(root), 'status', '--porcelain', '--untracked-files=no'], text=True).strip():
    raise RuntimeError(f'Modified runtime source: {root.name}')


def verify_nvidia_source():
  import alpamayo2_edge
  verify_checkout(Path(alpamayo2_edge.__file__).resolve().parents[2], NVIDIA_REVISION)


def verify_runtime():
  import tinygrad
  verify_checkout(Path(tinygrad.__file__).resolve().parents[1], TINYGRAD_REVISION)
  verify_nvidia_source()
  # ShadowAdapter invokes this inside its dedicated process after setting the pinned environment.
  # Bound the host staging and reference checksum scratch. GPU verification, packing and graphs remain upstream.
  from openpilot.selfdrive.alpamayo.selected import weights
  weights._upload_bulk = _upload_weights
  weights._word_hash = partial(_weight_word_hash, multiplier=weights.HASH_MULTIPLIER)
