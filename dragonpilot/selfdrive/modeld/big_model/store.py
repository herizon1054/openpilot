"""
dp - big driving models for the eGPU (chestnut): files on the device, selection and readiness.

Everything lives outside the git checkout, so an update never deletes a model:

  <root>/index.json              the model list as downloaded (catalog.py)
  <root>/sunnypilot.json         the models only sunnypilot has, as plain files (catalog.py)
  <root>/<id>/model.onnx         the download, checked by SHA-256 (its id); model.plain for a plain file (plain_model.py)
  <root>/<id>/model.json         its name, size, date and, for a plain file, its address
  <root>/<id>/model.pkl          compiled on this device, for this device's tinygrad (compile_model.py)
  <root>/<id>/compiled.json      what model.pkl was compiled with; written last, so it marks a complete compile
  <root>/cache/                  tinygrad's cache: GPU firmware and compiled kernels

modeld, the UI and dashy import this module: standard library and Params only, nothing heavy.
"""
import functools
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path

from openpilot.common.basedir import BASEDIR
from openpilot.common.hardware import PC

SELECTED_PARAM = "dp_dev_big_model"              # the picked model's id, empty = small model only
REQUEST_PARAM = "dp_dev_big_model_request"       # what the UI asks big_modeld to do
STATUS_PARAM = "dp_dev_big_model_status"         # what big_modeld is doing

# The big model openpilot itself ships, already compiled for the eGPU: the installer and the updater fetch it with git LFS.
# It is the index's Springbock Model (its model_checkpoint is that model's export), so that one needs no download and no
# compile. comma made it with tinygrad 9ae5c0bd; it was checked to load and run with this one, sunnypilot's 7972a9f5.
BUILTIN_ID = "833d8f965c5db6dcfdf4ef6a5ac29e1470283b3e10bb6c0fd9094c3cca5b6432"
BUILTIN_PKL = Path(BASEDIR) / "openpilot/selfdrive/modeld/models/big_driving_tinygrad.pkl"
BUILTIN_SIZE = 764648487  # a checkout without LFS has a pointer of 134 bytes there
BUILTIN_TINYGRAD = "8f0b0218c8bde7177eba8626d67a2db77bff6f7b"

# comma's ETCW Driving, lat2v-2 in TonyBinheWu's list: published compiled, see plain_model.py
LAT2V2_ID = "b42fec8f405c8f1d98c8a5ad8ca14c99d94b3de460461113f894f4366dd72520"

# raise when compile_model.py's output changes in a way modeld cannot read
ARTIFACT_VERSION = 1

_ID = re.compile(r"[0-9a-f]{64}")


def root() -> Path:
  if override := os.environ.get("DP_BIG_MODEL_ROOT"):
    return Path(override)
  return Path.home() / ".comma" / "dp_big_models" if PC else Path("/data/media/0/dp_big_models")


def valid_id(model_id) -> bool:
  return isinstance(model_id, str) and _ID.fullmatch(model_id) is not None


def model_dir(model_id: str) -> Path:
  if not valid_id(model_id):  # the id becomes a path, and dashy passes it on from the network
    raise ValueError(f"invalid model id {model_id!r}")
  return root() / model_id


def source_path(model_id: str) -> Path:
  """The download. Only a plain file has an address of its own, see catalog.py."""
  folder = model_dir(model_id)
  return folder / ("model.plain" if model_id == LAT2V2_ID or read_json(folder / "model.json").get("url") else "model.onnx")


def partial(model_id: str) -> bool:
  source = source_path(model_id)
  return source.with_name(source.name + ".part.json").is_file()


def pkl_path(model_id: str) -> Path:
  return BUILTIN_PKL if builtin(model_id) else model_dir(model_id) / "model.pkl"


def builtin(model_id: str) -> bool:
  if model_id != BUILTIN_ID:
    return False
  try:
    return BUILTIN_PKL.stat().st_size == BUILTIN_SIZE and tinygrad_id() == BUILTIN_TINYGRAD
  except OSError:
    return False


def cache_dir() -> Path:
  return root() / "cache"


def persistent_cache(params=None) -> Path | None:
  """cache_dir() for modeld. Compiling makes it, but the built-in model needs no compile: without it tinygrad would keep the
  GPU firmware in ~/.cache, which AGNOS empties on every boot. None while no big model was ever used."""
  folder = cache_dir()
  try:
    if not folder.is_dir():
      if params is None:
        from openpilot.common.params import Params
        params = Params()
      if selected(params) is None:
        return None
      folder.mkdir(parents=True, exist_ok=True)
  except OSError:
    return None
  return folder


@functools.cache
def tinygrad_id() -> str:
  """Identifies the tinygrad in this checkout. A pickle only loads in the tinygrad that wrote it."""
  tree = subprocess.run(["git", "-C", BASEDIR, "rev-parse", "HEAD:tinygrad_repo"], capture_output=True, text=True, check=False).stdout.strip()
  if re.fullmatch(r"[0-9a-f]{40}", tree):
    return tree
  # no git (a prebuilt copy): names and sizes, as reading every file takes seconds
  source = Path(BASEDIR) / "tinygrad_repo" / "tinygrad"
  digest = hashlib.sha256()
  for path in sorted(source.rglob("*.py")):
    digest.update(f"{path.relative_to(source)}:{path.stat().st_size};".encode())
  return digest.hexdigest()[:40]


def read_json(path: Path) -> dict:
  try:
    value = json.loads(path.read_bytes())
  except (OSError, ValueError):
    return {}
  return value if isinstance(value, dict) else {}


def write_json(path: Path, value: dict) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  tmp = path.with_name(path.name + ".tmp")
  with open(tmp, "w") as f:
    json.dump(value, f)
    f.flush()
    os.fsync(f.fileno())
  os.replace(tmp, path)


def compiled_info(model_id: str) -> dict:
  return read_json(model_dir(model_id) / "compiled.json")


def downloaded(model_id: str) -> bool:
  return source_path(model_id).is_file()  # it only takes this name once its hash was right


def compiled(model_id: str) -> bool:
  """Ready to drive with: compiled completely, by this checkout's tinygrad."""
  if builtin(model_id):
    return True
  info = compiled_info(model_id)
  try:
    return (info.get("version") == ARTIFACT_VERSION and info.get("tinygrad") == tinygrad_id()
            and pkl_path(model_id).stat().st_size == info.get("size"))
  except OSError:
    return False


def stale(model_id: str) -> bool:
  """Compiled once, but by another tinygrad: compile it again."""
  return bool(compiled_info(model_id)) and not compiled(model_id)


def selected(params) -> str | None:
  value = params.get(SELECTED_PARAM)
  return value if valid_id(value) else None


def ready_model(params=None) -> str | None:
  """The picked model, if it can drive."""
  if params is None:
    from openpilot.common.params import Params
    params = Params()
  model_id = selected(params)
  return model_id if model_id is not None and compiled(model_id) else None


def on_disk(model_id: str) -> bool:
  return model_dir(model_id).is_dir()


def disk_usage(model_id: str) -> int:
  total = 0
  for path in model_dir(model_id).rglob("*"):
    try:
      if path.is_file() and not path.is_symlink():
        total += path.stat().st_blocks * 512
    except OSError:
      pass
  return total
