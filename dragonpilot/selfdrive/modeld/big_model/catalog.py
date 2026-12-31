"""
dp - which big driving models there are.

The list is jetlink's model index (zoompilot/jetlink-model-index, MIT, by Zeph Leggett): every big model sunnypilot's
catalog, comma's master and comma's pull requests name, each with the SHA-256 of comma's own ONNX.

comma publishes some models only compiled, never as ONNX (Fidx, ETCW, Ass Driving Model), so the index cannot list them.
sunnypilot's catalog has them as plain files, which plain_model.py reads. Those, and only those, are taken from there.

lat2v-2 is added here: comma's ETCW Driving model as sunnypilot republishes it, unchanged. The name is the one
TonyBinheWu/sunnypilot carrot-wip lists it under, "lat2v-2(Nvidia)". It is not an NVIDIA model.
"""
import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from dragonpilot.selfdrive.modeld.big_model import store

INDEX_URL = "https://raw.githubusercontent.com/zoompilot/jetlink-model-index/main/index/v1.json"
SCHEMA = 1
# the catalog sunnypilot master reads (models/fetcher.py MODEL_URL_CHESTNUT). It gets a new number when their format changes
SUNNYPILOT_URL = "https://raw.githubusercontent.com/sunnypilot/sunnypilot-models/refs/heads/gh-pages/docs/driving_models_chestnut_v28.json"
SUNNYPILOT_FILES = "https://huggingface.co/datasets/sunnypilot/"
# constant inputs of those models, by comma commit, as comma's modeld there feeds them. The index has this for its own
PLAIN_INPUTS = {
  "3471915de772c645d60a563cc3c335b17da1fe0b": {"fidx": 3.0},  # Fidx: seconds ahead of its anchor, comma's default of 1 to 6
}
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
  id: str               # SHA-256 of the download
  name: str
  size: int             # bytes to download
  date: str = ""        # YYYY-MM-DD
  preview: bool = False  # a comma pull request, not merged
  recommended: bool = False
  input_values: dict = field(default_factory=dict)  # constant inputs beyond NATIVE_INPUTS
  url: str = ""         # where the download is, when it is not one of comma's LFS objects


LAT2V2 = BigModel(id=store.LAT2V2_ID, name="ETCW Driving (lat2v-2)", size=798295893, date="2026-11-21", url=LAT2V2_URL)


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


def with_onnx(index) -> set[str]:
  """The comma commits whose model the index lists."""
  if not isinstance(index, dict) or not isinstance(index.get("refs"), dict) or not isinstance(index.get("models"), list):
    return set()
  listed = {m.get("oid") for m in index["models"] if isinstance(m, dict)}
  return {ref for ref, entry in index["refs"].items() if isinstance(entry, dict) and entry.get("oid") in listed}


def parse_sunnypilot(data, skip: set[str]) -> list[dict]:
  """The big models of sunnypilot's catalog that are not of a commit in skip, without their size, which it does not say."""
  found = []
  for bundle in data.get("bundles") if isinstance(data, dict) and isinstance(data.get("bundles"), list) else []:
    try:
      ref, files = bundle["ref"], bundle["models"]
      uri = files[0]["artifact"]["download_uri"]
      oid, url, built = uri["sha256"], uri["url"], bundle.get("build_time")
      if (bundle["is_big"] is True and len(files) == 1 and ref not in skip and _REF.fullmatch(ref) and _SHA256.fullmatch(oid)
          and url.startswith(SUNNYPILOT_FILES)):
        found.append({"id": oid, "ref": ref, "name": str(bundle.get("display_name") or ref[:10]), "date": built[:10] if isinstance(built, str) else "",
                      "url": url})
    except (KeyError, IndexError, TypeError, AttributeError):
      continue
  return found


def _get(url: str, **headers):
  return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "dragonpilot", **headers}), timeout=TIMEOUT)


def plain_size(url: str) -> int:
  """The size of a plain file, 0 when it is something else."""
  from dragonpilot.selfdrive.modeld.big_model import plain_model  # numpy, which the UI and dashy do not need for the list
  with _get(url, Range=f"bytes=0-{len(plain_model.MAGIC) - 1}") as response:
    if response.status != 206 or response.read(len(plain_model.MAGIC)) != plain_model.MAGIC:
      return 0
    total = (response.headers.get("Content-Range") or "").rpartition("/")[2]
  return int(total) if total.isdecimal() else 0


def refresh() -> list[BigModel]:
  """Downloads both lists. The last ones that parsed stay in use when this fails."""
  with _get(INDEX_URL) as response:
    index = json.loads(response.read())
  parse(index)
  store.write_json(store.root() / "index.json", index)

  try:
    with _get(SUNNYPILOT_URL) as response:
      found = parse_sunnypilot(json.loads(response.read()), with_onnx(index))
  except urllib.error.HTTPError as e:
    if e.code not in (404, 410):  # gone for good one day: what was found last stays
      raise
    return models()
  path = store.root() / "sunnypilot.json"
  sizes = {m["id"]: m["size"] for m in _stored_plain(path)} | {LAT2V2.id: LAT2V2.size}
  error = None
  for entry in found:
    try:
      entry["size"] = sizes.get(entry["id"]) or plain_size(entry["url"])
    except OSError as e:  # the others are listed now, this one with the next refresh
      entry["size"], error = 0, e
  store.write_json(path, {"models": [m for m in found if m["size"]]})
  if error is not None:
    raise error
  return models()


def _stored_plain(path) -> list[dict]:
  entries = store.read_json(path).get("models")
  return [m for m in entries if isinstance(m, dict) and store.valid_id(m.get("id")) and _size(m.get("size"))] if isinstance(entries, list) else []


def models() -> list[BigModel]:
  """Everything to list: lat2v-2, the last downloaded lists, newest first, then models on disk that are in neither."""
  index = store.read_json(store.root() / "index.json")
  try:
    listed = parse(index)
  except ValueError:
    listed = []
  onnx = with_onnx(index)
  listed += [BigModel(id=m["id"], name=str(m.get("name")), size=m["size"], date=str(m.get("date") or ""), url=str(m.get("url") or ""),
                      input_values=PLAIN_INPUTS.get(m.get("ref"), {}))
             for m in _stored_plain(store.root() / "sunnypilot.json") if m.get("ref") not in onnx]
  listed.sort(key=lambda m: m.date, reverse=True)
  known = {LAT2V2.id, *(m.id for m in listed)}
  extra = []
  if store.root().is_dir():
    for path in sorted(store.root().iterdir()):
      if path.is_dir() and path.name not in known and _SHA256.fullmatch(path.name):
        info = store.read_json(path / "model.json")
        extra.append(BigModel(id=path.name, name=info.get("name") or path.name[:12], size=_size(info.get("size")), date=info.get("date") or "",
                              input_values=info.get("input_values") or {}, url=info.get("url") or ""))
  return [LAT2V2, *(m for m in listed if m.id != LAT2V2.id), *extra]


def find(model_id: str) -> BigModel | None:
  return next((m for m in models() if m.id == model_id), None)
