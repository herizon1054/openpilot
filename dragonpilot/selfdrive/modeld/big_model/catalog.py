"""
dp - which big driving models there are.

The list is jetlink's model index (zoompilot/jetlink-model-index, MIT, by Zeph Leggett): every big model sunnypilot's
catalog, comma's master and comma's pull requests name, each with the SHA-256 of comma's own ONNX. sunnypilot's catalog
itself holds pickles compiled for sunnypilot's loader and tinygrad, which this branch cannot load.

NVIDIA Alpamayo 2 Edge is added here, as TonyBinheWu's r1 and r2 fine-tunes: it is not a comma model and has its own runtime (openpilot/selfdrive/alpamayo).
"""
import re
import urllib.request
import json
from dataclasses import dataclass, field

from dragonpilot.selfdrive.modeld.big_model import store

INDEX_URL = "https://raw.githubusercontent.com/zoompilot/jetlink-model-index/main/index/v1.json"
SCHEMA = 1
TIMEOUT = 15.0

# the inputs this branch's modeld feeds. State inputs come in pairs with a next_ output
NATIVE_INPUTS = {"new_img", "desire", "traffic_convention", "action_t"}

ALPAMAYO_NAMES = {store.ALPAMAYO_R2: "NVIDIA Alpamayo 2 Edge C4 r2", store.ALPAMAYO_R1: "NVIDIA Alpamayo 2 Edge C4 r1"}
ALPAMAYO_SIZE = 4_300_000_000  # weights 3.1 GB, its own Python runtime about 1.1 GB

_SHA256 = re.compile(r"[0-9a-f]{64}")
_REF = re.compile(r"[0-9a-f]{40}")


@dataclass(frozen=True)
class BigModel:
  id: str               # SHA-256 of the ONNX, or one of store.ALPAMAYO_IDS
  name: str
  size: int             # bytes to download
  date: str = ""        # YYYY-MM-DD
  preview: bool = False  # a comma pull request, not merged
  recommended: bool = False
  input_values: dict = field(default_factory=dict)  # constant inputs beyond NATIVE_INPUTS

  @property
  def alpamayo(self) -> bool:
    return self.id in store.ALPAMAYO_IDS


def alpamayo_models() -> list[BigModel]:
  # the second one shares everything but a few KB with the first: size 0 is not shown
  size = 0 if any(store.alpamayo_installed(m) for m in store.ALPAMAYO_IDS) else ALPAMAYO_SIZE
  return [BigModel(id=m, name=ALPAMAYO_NAMES[m], size=size) for m in store.ALPAMAYO_IDS]


def _size(value) -> int:
  return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def parse(data) -> list[BigModel]:
  """The index's models, newest first. Raises ValueError when it is not an index this version reads."""
  if not isinstance(data, dict) or data.get("schema") != SCHEMA:
    raise ValueError("unsupported model index")
  refs = data.get("refs") if isinstance(data.get("refs"), dict) else {}
  models, seen = [], set()
  for entry in data.get("models") if isinstance(data.get("models"), list) else []:
    if not isinstance(entry, dict):
      continue
    oid, ref, size = entry.get("oid"), entry.get("ref"), _size(entry.get("size"))
    if not (isinstance(oid, str) and _SHA256.fullmatch(oid) and isinstance(ref, str) and _REF.fullmatch(ref) and size) or oid in seen:
      continue
    seen.add(oid)
    inputs = refs.get(ref, {}).get("inputs") if isinstance(refs.get(ref), dict) else None
    values = {k: float(v) for k, v in inputs.items() if isinstance(v, (int, float)) and not isinstance(v, bool)} if isinstance(inputs, dict) else {}
    built = entry.get("build_time")
    models.append(BigModel(id=oid, name=str(entry.get("name") or ref[:10]), size=size, date=built[:10] if isinstance(built, str) else "",
                           preview=bool(entry.get("pr")), recommended=ref == data.get("default"), input_values=values))
  if not models:
    raise ValueError("the model index lists nothing")
  return sorted(models, key=lambda m: m.date, reverse=True)


def refresh() -> list[BigModel]:
  """Downloads the index. The last one that parsed stays in use when this fails."""
  with urllib.request.urlopen(urllib.request.Request(INDEX_URL, headers={"User-Agent": "dragonpilot"}), timeout=TIMEOUT) as response:
    data = json.loads(response.read())
  parse(data)
  store.write_json(store.root() / "index.json", data)
  return models()


def models() -> list[BigModel]:
  """Everything to list: the last downloaded index, plus Alpamayo, plus models on disk the index no longer lists."""
  try:
    listed = parse(store.read_json(store.root() / "index.json"))
  except ValueError:
    listed = []
  known = {m.id for m in listed}
  extra = []
  if store.root().is_dir():
    for path in sorted(store.root().iterdir()):
      if path.is_dir() and path.name not in known and _SHA256.fullmatch(path.name):
        info = store.read_json(path / "model.json")
        extra.append(BigModel(id=path.name, name=info.get("name") or path.name[:12], size=_size(info.get("size")), date=info.get("date") or "",
                              input_values=info.get("input_values") or {}))
  return [*alpamayo_models(), *listed, *extra]


def find(model_id: str) -> BigModel | None:
  return next((m for m in models() if m.id == model_id), None)
