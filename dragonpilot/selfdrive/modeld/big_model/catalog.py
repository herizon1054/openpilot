"""
dp - which big driving models there are.

The list is jetlink's model index (zoompilot/jetlink-model-index, MIT, by Zeph Leggett): every big model sunnypilot's
catalog, comma's master and comma's pull requests name, each with the SHA-256 of comma's own ONNX. sunnypilot's catalog
itself holds pickles compiled for sunnypilot's loader and tinygrad, which this branch cannot load.

lat2v-2 is added here: the NVIDIA entry of TonyBinheWu/sunnypilot carrot-wip. Its file is comma's ETCW Driving model as
sunnypilot republishes it, unchanged; comma never published the ONNX, so the index does not have it.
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

LAT2V2_URL = "/".join((
  "https://huggingface.co/datasets/sunnypilot/sunnypilot_models_v1/resolve/e0039ca973595a16b35141511c9a62a4e7b90bd4/models/recompiled1",
  "model-ETCW%20Driving%20%28November%2021%2C%202026%29-905/driving_etcw_driving_november_21_2026_tinygrad.pkl"))

_SHA256 = re.compile(r"[0-9a-f]{64}")
_REF = re.compile(r"[0-9a-f]{40}")


@dataclass(frozen=True)
class BigModel:
  id: str               # SHA-256 of the download, or store.ALPAMAYO_R2
  name: str
  size: int             # bytes to download
  date: str = ""        # YYYY-MM-DD
  preview: bool = False  # a comma pull request, not merged
  recommended: bool = False
  input_values: dict = field(default_factory=dict)  # constant inputs beyond NATIVE_INPUTS
  url: str = ""         # where the download is, when it is not one of comma's LFS objects

  @property
  def alpamayo(self) -> bool:
    return self.id in store.ALPAMAYO_IDS


LAT2V2 = BigModel(id=store.LAT2V2_ID, name="lat2v-2 (NVIDIA) = ETCW Driving", size=798295893, date="2026-11-21", url=LAT2V2_URL)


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
  """Everything to list: the last downloaded index, plus lat2v-2, plus models on disk the index no longer lists."""
  try:
    listed = parse(store.read_json(store.root() / "index.json"))
  except ValueError:
    listed = []
  known = {LAT2V2.id, *(m.id for m in listed)}
  extra = []
  if store.root().is_dir():
    for path in sorted(store.root().iterdir()):
      if path.is_dir() and path.name not in known and _SHA256.fullmatch(path.name):
        info = store.read_json(path / "model.json")
        extra.append(BigModel(id=path.name, name=info.get("name") or path.name[:12], size=_size(info.get("size")), date=info.get("date") or "",
                              input_values=info.get("input_values") or {}))
  if store.on_disk(store.ALPAMAYO_R2):
    extra.append(BigModel(id=store.ALPAMAYO_R2, name="NVIDIA Alpamayo 2 Edge C4 r1 / r2", size=0))
  return [LAT2V2, *(m for m in listed if m.id != LAT2V2.id), *extra]


def find(model_id: str) -> BigModel | None:
  return next((m for m in models() if m.id == model_id), None)
