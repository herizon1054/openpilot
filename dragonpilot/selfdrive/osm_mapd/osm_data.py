"""圖資下載、更新、刪除（背景執行緒，在 osm_mapd_launcher 裡跑）。

  台灣：opview-osm 最新版 Release 的 tw_roads.bin.gz ＋ tw_roads_ground.bin.gz（清單 tw_signals.json），
        和 osm_mapd 用的 TWRD 格式相同；多了各縣市政府資料補上的號誌。
  中國大陸：同一個 repo 固定標籤 cn-roads 的各省 .opj（清單 roads.json）。
  台灣測速照相：Candy0707/osm_mapd 的 cameras-latest（警政署＋OSM，每天更新，約 0.1 MB），跟著台灣圖資一起下載 / 刪除。
  都核對 SHA256 才啟用。Go 程式偵測到檔案變動會自己重新載入。

  - 還沒下載的地區：有網路就下載（行車中也會，不影響比對）。
  - 更新：每 24 小時檢查一次，也可以手動檢查（CHECK_PARAM）；只在停車時下載新版。
  - 關掉的地區：刪除檔案；下載到一半就停止並清掉。
"""
import hashlib
import json
import os
import shutil
import tarfile
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

from openpilot.common.hardware import PC
from openpilot.common.hardware.hw import Paths
from openpilot.common.swaglog import cloudlog
from dragonpilot.selfdrive.osm_mapd.regions import ALL, CHINA, TAIWAN, param_of

DATA_DIR = (Path(Paths.comma_home()) / "media/0/osm" if PC else Path("/data/media/0/osm")) / "offline"
REPO = "herizon1054/opview-osm"
TW_BASE = f"https://github.com/{REPO}/releases/latest/download"
CN_BASE = f"https://github.com/{REPO}/releases/download/cn-roads"
CAM_MANIFEST = "https://github.com/Candy0707/osm_mapd/releases/download/cameras-latest/cameras-manifest.json"
CHECK_PARAM = "OsmMapdCheckUpdate"   # 設定頁按「檢查更新」
CHECK_EVERY_S = 24 * 3600
RETRY_S = 60.0
POLL_S = 2.0
CHUNK = 256 * 1024
FREE_MARGIN = 500 * 1024 * 1024
TW_FILES = (("roads", "tw_roads.bin.gz"), ("ground", "tw_roads_ground.bin.gz"))


def installed_regions(data_dir: Path = DATA_DIR) -> dict[str, dict]:
  """installed.json：{地區: {version, sha256, size}}"""
  try:
    inst = json.loads((data_dir / "installed.json").read_text())
  except (OSError, ValueError):
    return {}
  return {r: m for r, m in inst.items() if r in ALL} if isinstance(inst, dict) else {}


def pending_delete(params, data_dir: Path = DATA_DIR) -> bool:
  """有地區已關掉、檔案還在。manager 每圈都會問，只讀一個小檔。"""
  return any(not params.get_bool(param_of(r)) for r in installed_regions(data_dir))


class Cancelled(Exception):
  pass


def fetch_json(url: str) -> dict:
  req = urllib.request.Request(url, headers={"User-Agent": "dp-osm"})
  with urllib.request.urlopen(req, timeout=20) as r:
    return json.loads(r.read())


def download(url: str, dst: Path, size: int, sha256: str, keep_going: Callable[[int], bool]) -> None:
  """下載到 dst（先寫 .part，可續傳；核對 SHA256 後才換上）。keep_going(已下載) 回傳 False 就停。"""
  dst.parent.mkdir(parents=True, exist_ok=True)
  part = dst.parent / f"{dst.name}.{sha256[:8]}.part"
  for old in dst.parent.glob(f"{dst.name}.*.part"):
    if old != part:
      old.unlink(missing_ok=True)
  have = part.stat().st_size if part.exists() else 0
  if have > size:
    part.unlink()
    have = 0
  if shutil.disk_usage(dst.parent).free < size - have + FREE_MARGIN:
    raise OSError("not enough space")
  if have < size:
    headers = {"User-Agent": "dp-osm"}
    if have:
      headers["Range"] = f"bytes={have}-"
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=30) as r:
      if have and r.status != 206:
        have = 0
      with part.open("ab" if have else "wb") as f:
        while chunk := r.read(CHUNK):
          f.write(chunk)
          have += len(chunk)
          if not keep_going(have):
            raise Cancelled
          if have > size:
            break
  h = hashlib.sha256()
  with part.open("rb") as f:
    while chunk := f.read(CHUNK):
      h.update(chunk)
  if h.hexdigest() != sha256.lower():
    if have >= size:
      part.unlink()   # 內容不對，下次重抓；只是斷線就留著續傳
    raise OSError("checksum mismatch")
  os.replace(part, dst)


class RegionData:
  """data_dir/{roads,ground}（台灣）、data_dir/cn/<id>.opj（各省）、data_dir/installed.json（已安裝版本）"""
  def __init__(self, params, data_dir: Path, language: Callable[[], str]):
    self.params = params
    self.dir = data_dir
    self.language = language
    self.onroad = False
    self.progress: dict[str, int] = {}      # 正在下載的地區 -> %
    self.waiting: set[str] = set()          # 要下載但還沒成功（沒網路等）
    self._stop = threading.Event()
    self._last_check = {TAIWAN: 0.0, "cn": 0.0}
    self._retry_at: dict[str, float] = {}
    self._catalog: dict[str, dict] = {}
    self._cam_next = 0.0
    self.check = ""           # 手動檢查更新的結果："" / checking / latest / updated / failed
    self._check_installed = False

  # ---------------------------------------------------------------- 狀態
  def _load(self) -> dict[str, dict]:
    try:
      d = json.loads((self.dir / "installed.json").read_text())
      return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
      return {}

  def _save(self, inst: dict[str, dict]) -> None:
    self.dir.mkdir(parents=True, exist_ok=True)
    tmp = self.dir / "installed.json.tmp"
    tmp.write_text(json.dumps(inst))
    os.replace(tmp, self.dir / "installed.json")

  def paths(self, region: str) -> list[Path]:
    if region == TAIWAN:
      return [self.dir / d / f for d, f in TW_FILES]
    return [self.dir / "cn" / f"{region}.opj"]

  def installed(self) -> dict[str, dict]:
    """{地區: {version, sha256, size}}；檔案不在就不算"""
    return {r: m for r, m in self._load().items() if r in ALL and self.paths(r)[0].exists()}

  def wanted(self) -> list[str]:
    # 第一次使用：繁體中文直接下載台灣，其他語言由使用者選
    if self.params.get(param_of(TAIWAN)) is None and self.language() == "zh-CHT":
      self.params.put_bool(param_of(TAIWAN), True)
    return [r for r in ALL if self.params.get_bool(param_of(r))]

  # ---------------------------------------------------------------- 動作
  def delete(self, region: str) -> None:
    for p in self.paths(region):
      for f in [p, *p.parent.glob(p.name + ".*.part")]:
        f.unlink(missing_ok=True)
    if region == TAIWAN:   # Go 程式解壓出來的檔案
      for f in (self.dir / "roads").glob("tw_roads.*.bin*"):
        f.unlink(missing_ok=True)
      for d in ("cameras", "cameras.new", "cameras.old"):
        shutil.rmtree(self.dir / d, ignore_errors=True)
      self._cam_next = 0.0
    inst = self._load()
    if inst.pop(region, None) is not None:
      self._save(inst)
      cloudlog.info(f"osm_data: deleted {region}")

  def _refresh_catalog(self, region: str) -> None:
    if region == TAIWAN:
      d = fetch_json(f"{TW_BASE}/tw_signals.json")
      files = [d["roads"]] + ([d["ground"]] if d.get("ground") else [])
      self._catalog[TAIWAN] = {"version": d["osm_date"][:10].replace("-", ""), "sha256": files[0]["sha256"],
                               "files": [(f"{TW_BASE}/{f['file']}", self.dir / sub / f["file"], int(f["size"]), f["sha256"])
                                         for f, (sub, _) in zip(files, TW_FILES, strict=False)]}
    else:
      for m in fetch_json(f"{CN_BASE}/roads.json")["maps"]:
        if m["id"] in CHINA:
          self._catalog[m["id"]] = {"version": m["version"], "sha256": m["sha256"],
                                    "files": [(f"{CN_BASE}/{m['file']}", self.paths(m["id"])[0], int(m["size"]), m["sha256"])]}
    self._last_check[TAIWAN if region == TAIWAN else "cn"] = time.monotonic()

  def _install(self, region: str) -> None:
    c = self._catalog[region]
    total = sum(f[2] for f in c["files"])
    done = 0
    # 地面高程先放，道路檔最後換上，Go 端重新載入時兩個才對得上
    for url, dst, size, sha in reversed(c["files"]):
      def keep_going(have: int, base=done) -> bool:
        self.progress[region] = min(int((base + have) * 100 / total), 100)
        return not self._stop.is_set() and self.params.get_bool(param_of(region))
      download(url, dst, size, sha, keep_going)
      done += size
    inst = self._load()
    inst[region] = {"version": c["version"], "sha256": c["sha256"], "size": total}
    self._save(inst)
    cloudlog.info(f"osm_data: installed {region} {c['version']}")

  def delete_unwanted(self, wanted: list[str]) -> None:
    on_disk = self._load()
    for r in ALL:
      if r not in wanted and (r in on_disk or any(p.exists() or any(p.parent.glob(p.name + ".*.part")) for p in self.paths(r))):
        self.delete(r)

  def _update_cameras(self) -> None:
    """台灣測速點。很小，行車中也更新；失敗不影響道路資料。"""
    now = time.monotonic()
    if now < self._cam_next:
      return
    self._cam_next = now + RETRY_S * 10
    try:
      a = next(x for x in fetch_json(CAM_MANIFEST)["artifacts"] if x["region_id"] == "TW")
      cur, new, old = (self.dir / d for d in ("cameras", "cameras.new", "cameras.old"))
      marker = cur / ".sha256"
      if not marker.exists() or marker.read_text() != a["sha256"]:
        shutil.rmtree(new, ignore_errors=True)
        tgz = new / "cameras.tar.gz"
        download(a["download_url"], tgz, int(a["size_bytes"]), a["sha256"], lambda _: not self._stop.is_set())
        with tarfile.open(tgz) as t:
          t.extractall(new, filter="data")
        tgz.unlink()
        (new / ".sha256").write_text(a["sha256"])
        shutil.rmtree(old, ignore_errors=True)
        if cur.exists():
          os.replace(cur, old)
        os.replace(new, cur)
        shutil.rmtree(old, ignore_errors=True)
        cloudlog.info(f"osm_data: speed cameras {a.get('version')}")
      self._cam_next = now + CHECK_EVERY_S
    except (Cancelled, OSError, ValueError, KeyError, StopIteration, tarfile.TarError) as e:
      cloudlog.warning(f"osm_data: speed cameras failed, retry later: {e!r}")

  def step(self) -> None:
    """一輪：先刪不要的，再下載 / 更新一個地區。"""
    if self.params.get_bool(CHECK_PARAM) and not self.onroad:   # 行車中先記著，停車再檢查
      self.params.put_bool(CHECK_PARAM, False)
      self.check, self._check_installed = "checking", False
      self._last_check = dict.fromkeys(self._last_check, 0.0)
      self._catalog.clear()
      self._retry_at.clear()
      self._cam_next = 0.0
    wanted = self.wanted()
    self.delete_unwanted(wanted)
    inst = self.installed()
    self.waiting = {r for r in wanted if r not in inst}
    if TAIWAN in inst:
      self._update_cameras()
    self._retry_at = {r: t for r, t in self._retry_at.items() if r in wanted}   # 關掉再開 = 立刻重試
    now = time.monotonic()
    for r in sorted(wanted, key=lambda r: r in inst):   # 還沒有的優先
      if now < self._retry_at.get(r, 0.0):
        continue
      group = TAIWAN if r == TAIWAN else "cn"
      due = self._last_check[group] == 0.0 or now - self._last_check[group] > CHECK_EVERY_S
      if r in inst and self.onroad:
        continue
      if r in inst and not due and r in self._catalog and self._catalog[r]["sha256"] == inst[r]["sha256"]:
        continue
      try:
        if due or r not in self._catalog:
          self._refresh_catalog(r)
        if r in inst and self._catalog[r]["sha256"] == inst[r]["sha256"]:
          continue
        self.progress[r] = 0
        self._install(r)
        self._check_installed = True
      except Cancelled:
        pass   # 下一輪會刪掉
      except (OSError, ValueError, KeyError) as e:   # URLError 是 OSError
        cloudlog.warning(f"osm_data: {r} failed, retry later: {e!r}")
        self._retry_at[r] = time.monotonic() + RETRY_S
        if self.check == "checking":
          self.check = "failed"
        self._last_check[group] = 0.0   # 清單可能已換版（latest 換新），下次重抓
      finally:
        self.progress.pop(r, None)
      return
    if self.check == "checking" and not self.onroad:   # 全部看過了（行車中已安裝的會跳過，不算）
      self.check = "updated" if self._check_installed else "latest"

  def run(self) -> None:
    try:
      os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), 10)   # 只降這個執行緒：下載、算 SHA256 時不和畫面搶 CPU
    except OSError:
      pass
    while not self._stop.wait(POLL_S):
      try:
        self.step()
      except Exception:
        cloudlog.exception("osm_data: step failed")
        self._stop.wait(RETRY_S)

  def start(self) -> None:
    threading.Thread(target=self.run, name="osm_data", daemon=True).start()

  def stop(self) -> None:
    self._stop.set()

  def status(self) -> dict[str, dict]:
    """給裝置設定頁：{地區: {version, size, pct?, waiting?}}"""
    out = {r: {"version": m["version"], "size": m["size"]} for r, m in self.installed().items()}
    for r, pct in list(self.progress.items()):
      out.setdefault(r, {})["pct"] = pct
    for r in list(self.waiting):
      if r not in self.progress and "version" not in out.get(r, {}):
        out.setdefault(r, {})["waiting"] = True
    return out
