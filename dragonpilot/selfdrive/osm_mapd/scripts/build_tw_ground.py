#!/usr/bin/env python3
"""為 tw_roads.bin.gz 產生內政部 20m DTM 道路點地面高程（tw_roads_ground.bin.gz / TWGH 格式）。

支援三種來源：
1. --dtm-dir <dir>：直接讀取本機已下載好的 DTM zip / asc / xyz 檔案。
2. --download：以標準瀏覽器標頭自 data.gov.tw (178729) 下載各縣市 DTM；若內政部封鎖海外機房 IP 回傳 403，
   可自動或透過 --dtm-release-url（或環境變數 DTM_RELEASE_URL）改從自託管 GitHub Release（例如 dtm-base）拉取。
3. --download-only：僅下載各縣市 DTM 至 --cache 目錄（方便在台灣本機一次抓齊打包上傳至 dtm-base Release）。
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import os
import re
import struct
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_tw_roads import HEADER, POINT, WAY  # noqa: E402

DTM_INDEX_URL = (
  "https://opdadm.moi.gov.tw/api/v1/no-auth/resource/api/dataset/B6219841-E247-4743-958D-77FB61067092/"
  "resource/D788C60B-33CB-4A84-A438-EC6E8B7060F1/download"
)
BROWSER_HEADERS = {
  "User-Agent": (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
  ),
  "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
  "Accept-Language": "zh-TW,zh;q=0.9,en;q=0.8",
  "Referer": "https://data.gov.tw/",
}
NO_GROUND = -32768
ZONE119 = ("澎湖", "金門", "連江", "馬祖")
CELL = 20.0


def log(*a):
  print(*a, flush=True)


def read_points(roads_gz: str) -> tuple[np.ndarray, np.ndarray, bytes]:
  data = open(roads_gz, "rb").read()
  raw = gzip.decompress(data)
  h = HEADER.unpack_from(raw, 0)
  n_ways, n_pts = h[3], h[4]
  o = HEADER.size + n_ways * WAY.size
  arr = np.frombuffer(raw, dtype=np.dtype([("lat", "<i4"), ("lon", "<i4"), ("f", "u1")]), count=n_pts, offset=o)
  assert POINT.size == 9
  return arr["lat"] / 1e7, arr["lon"] / 1e7, hashlib.sha256(data).digest()[:4]


# ------------------------------------------------------------------ DTM 讀取
def _parse_asc(text: str):
  hdr = {}
  lines = text.splitlines()
  i = 0
  while i < len(lines) and re.match(r"^[A-Za-z_]+\s", lines[i]):
    k, v = lines[i].split()[:2]
    hdr[k.lower()] = float(v)
    i += 1
  nc, nr, cs = int(hdr["ncols"]), int(hdr["nrows"]), hdr["cellsize"]
  x0 = hdr.get("xllcorner", hdr.get("xllcenter", 0) - cs / 2)
  y0 = hdr.get("yllcorner", hdr.get("yllcenter", 0) - cs / 2)
  nd = hdr.get("nodata_value", -9999)
  z = np.array(" ".join(lines[i:]).split(), dtype=np.float32).reshape(nr, nc)[::-1]  # 由南往北
  z[z == nd] = np.nan
  ys, xs = np.mgrid[0:nr, 0:nc]
  return (x0 + (xs + 0.5) * cs).ravel(), (y0 + (ys + 0.5) * cs).ravel(), z.ravel()


SKIP_EXTS = {
  ".hdr", ".xml", ".prj", ".tfw", ".jgw", ".dbf", ".shp", ".shx", ".cpg",
  ".pdf", ".doc", ".docx", ".xls", ".xlsx", ".jpg", ".jpeg", ".png", ".bmp",
  ".ovr", ".aux", ".md", ".html", ".json", ".qml", ".sld", ".lyr", ".tif", ".tiff",
}
_XYZ_LINE_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)[\s,]+(-?\d+(?:\.\d+)?)[\s,]+(-?\d+(?:\.\d+)?)\s*$")


def _parse_xyz(text: str):
  # 只擷取嚴格為「每行三個數字（E N H 或 N E H）」的資料列，避免把檔頭/日期/代碼混入座標
  rows = []
  for line in text.splitlines():
    m = _XYZ_LINE_RE.match(line)
    if m:
      rows.append((float(m.group(1)), float(m.group(2)), float(m.group(3))))
  if len(rows) < 4:
    return None
  vals = np.array(rows, dtype=np.float64)
  a, b, h = vals[:, 0], vals[:, 1], vals[:, 2]
  if np.median(a) > 1_000_000:  # 第一欄是 N（TWD97 N 約 2.4e6～2.9e6，E 約 1.5e5～3.6e5）
    a, b = b, a
  return a, b, h


def read_grid(name: str, blob: bytes):
  """回傳 (E, N, H) 陣列；不認得的格式或非高程檔回傳 None"""
  ext = os.path.splitext(name)[1].lower()
  if ext in SKIP_EXTS:
    return None
  # 略過明顯二進位檔（含 NUL byte）
  if b"\x00" in blob[:1024]:
    return None
  try:
    text = blob.decode("utf-8")
  except UnicodeDecodeError:
    text = blob.decode("cp950", errors="ignore")
  head = text[:512].lower()
  if "ncols" in head and "nrows" in head:
    return _parse_asc(text)
  return _parse_xyz(text)


def iter_dtm_files(paths):
  """(檔名, 原始 zip / 檔案名稱, bytes)，zip 會遞迴展開"""
  for p in paths:
    if p.lower().endswith(".zip"):
      with zipfile.ZipFile(p) as z:
        for info in z.infolist():
          if info.is_dir():
            continue
          blob = z.read(info)
          if info.filename.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(blob)) as z2:
              for i2 in z2.infolist():
                if not i2.is_dir():
                  yield i2.filename, os.path.basename(p), z2.read(i2)
          else:
            yield info.filename, os.path.basename(p), blob
    else:
      yield os.path.basename(p), os.path.basename(p), open(p, "rb").read()


# ------------------------------------------------------------------ 取樣
def sample(lat, lon, ground, files, transformers):
  """把每一份 DTM 檔（一個縣市 / 一幅）做成規則格網，對落在範圍內、還沒有高程的道路點做雙線性內插"""
  for fname, src, blob in files:
    if "schema" in (src + fname).lower():
      continue
    g = read_grid(fname, blob)
    if g is None:
      continue
    e, n, h = (np.asarray(x, dtype=np.float64) for x in g)
    # 嚴格過濾台灣本島＋離島 TWD97 TM2 合理座標與海拔範圍，避免異常點撐爆記憶體
    ok = (
      np.isfinite(e) & np.isfinite(n) & np.isfinite(h)
      & (e >= 50_000.0) & (e <= 500_000.0)
      & (n >= 2_350_000.0) & (n <= 2_950_000.0)
      & (h >= -500.0) & (h <= 4_500.0)
    )
    e, n, h = e[ok], n[ok], h[ok]
    if len(h) < 4:
      continue
    zone = 119 if any(k in src + fname for k in ZONE119) else 121
    tf = transformers[zone]
    e0, n0 = e.min(), n.min()
    ix = np.rint((e - e0) / CELL).astype(np.int64)
    iy = np.rint((n - n0) / CELL).astype(np.int64)
    ny, nx = int(iy.max()) + 1, int(ix.max()) + 1
    if nx <= 1 or ny <= 1 or nx * ny > 60_000_000:
      log(f"  [略過異常格網] {src}/{fname}：shape=({ny}, {nx}), pts={len(h)}")
      continue
    grid = np.full((ny, nx), np.nan, dtype=np.float32)
    grid[iy, ix] = h
    # 道路點 → TM2
    todo = np.flatnonzero(ground == NO_GROUND)
    if len(todo) == 0:
      break
    pe, pn = tf(lon[todo], lat[todo])
    pe, pn = np.asarray(pe), np.asarray(pn)
    fx = (pe - e0) / CELL
    fy = (pn - n0) / CELL
    inside = (fx >= 0) & (fy >= 0) & (fx < grid.shape[1] - 1) & (fy < grid.shape[0] - 1)
    if not inside.any():
      continue
    idx = todo[inside]
    fx, fy = fx[inside], fy[inside]
    x0, y0 = np.floor(fx).astype(np.int64), np.floor(fy).astype(np.int64)
    dx, dy = fx - x0, fy - y0
    z00, z10 = grid[y0, x0], grid[y0, x0 + 1]
    z01, z11 = grid[y0 + 1, x0], grid[y0 + 1, x0 + 1]
    z = z00 * (1 - dx) * (1 - dy) + z10 * dx * (1 - dy) + z01 * (1 - dx) * dy + z11 * dx * dy
    good = np.isfinite(z)
    ground[idx[good]] = np.clip(np.rint(z[good] * 10), -32767, 32767).astype(np.int16)
    log(f"  {src}/{fname}：{len(h)} 格點，填入 {int(good.sum())} 個道路點")


def make_transformers():
  from pyproj import Transformer
  out = {}
  for zone, epsg in ((121, 3826), (119, 3825)):
    t = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    out[zone] = lambda lo, la, t=t: t.transform(lo, la)
  return out


def _encode_url(url: str) -> str:
  """將含有中文字元或空白的 URL 路徑正確 percent-encoding，避免 http.client ASCII 編碼錯誤。"""
  parts = urllib.parse.urlsplit(url)
  return urllib.parse.urlunsplit((
    parts.scheme,
    parts.netloc,
    urllib.parse.quote(parts.path, safe="/:%@!$&'()*+,;=-._~"),
    urllib.parse.quote(parts.query, safe="=&/:%@!$'()*+,;?-._~"),
    urllib.parse.quote(parts.fragment, safe="/:%@!$&'()*+,;=-._~"),
  ))


def _download_file(url: str, dest: str, timeout: int = 600, retries: int = 2) -> None:
  """以標準瀏覽器標頭下載檔案，含重試與清楚的錯誤網址記錄。"""
  encoded_url = _encode_url(url)
  last_err: Exception | None = None
  for attempt in range(1, retries + 1):
    req = urllib.request.Request(encoded_url, headers=BROWSER_HEADERS)
    try:
      with urllib.request.urlopen(req, timeout=timeout) as resp, open(dest + ".tmp", "wb") as f:
        while chunk := resp.read(1 << 20):
          f.write(chunk)
      os.replace(dest + ".tmp", dest)
      return
    except urllib.error.HTTPError as e:
      if os.path.exists(dest + ".tmp"):
        os.remove(dest + ".tmp")
      log(f"  [HTTP {e.code}] 下載失敗 (第 {attempt}/{retries} 次): {url}")
      last_err = e
      if e.code == 403:
        break  # 403 通常為 WAF 或海外 IP 封鎖，無需重複等待
    except Exception as e:
      if os.path.exists(dest + ".tmp"):
        os.remove(dest + ".tmp")
      log(f"  [錯誤] 下載失敗 (第 {attempt}/{retries} 次): {url} -> {e}")
      last_err = e
    if attempt < retries:
      time.sleep(2)
  assert last_err is not None
  raise last_err


def download_from_release(release_url: str, cache: str) -> list[str]:
  """從自託管 GitHub Release（例如 dtm-base 的 tw_dtm_20m.tar.gz 或 .zip）下載並解壓至 cache。"""
  os.makedirs(cache, exist_ok=True)
  existing = sorted(
    os.path.join(cache, f) for f in os.listdir(cache)
    if not f.endswith(".tmp") and os.path.isfile(os.path.join(cache, f))
  )
  if existing:
    log(f"使用既有快取 {len(existing)} 個 DTM 檔（略過下載 {release_url}）")
    return existing

  log(f"從自託管 Release 下載 DTM 壓縮包：{release_url}")
  is_tar = release_url.lower().endswith((".tar.gz", ".tgz", ".tar"))
  archive_path = os.path.join(cache, "_dtm_release.tar.gz" if is_tar else "_dtm_release.zip")
  _download_file(release_url, archive_path, timeout=600, retries=2)

  if is_tar:
    with tarfile.open(archive_path, "r:*") as tf:
      for m in tf.getmembers():
        if m.isfile():
          base = os.path.basename(m.name)
          if not base or base.startswith("."):
            continue
          src = tf.extractfile(m)
          if src is not None:
            with open(os.path.join(cache, base), "wb") as out_f:
              out_f.write(src.read())
  else:
    with zipfile.ZipFile(archive_path) as zf:
      for info in zf.infolist():
        if not info.is_dir():
          base = os.path.basename(info.filename)
          if not base or base.startswith("."):
            continue
          with open(os.path.join(cache, base), "wb") as out_f:
            out_f.write(zf.read(info))
  os.remove(archive_path)

  return sorted(
    os.path.join(cache, f) for f in os.listdir(cache)
    if not f.endswith(".tmp") and os.path.isfile(os.path.join(cache, f))
  )


def download_all(cache: str, release_url: str = "") -> list[str]:
  os.makedirs(cache, exist_ok=True)
  # 若有指定自託管 Release 鏡像（最穩、免除內政部封鎖海外機房 IP），優先使用
  if release_url:
    return download_from_release(release_url, cache)

  req = urllib.request.Request(DTM_INDEX_URL, headers=BROWSER_HEADERS)
  text = urllib.request.urlopen(req, timeout=60).read().decode("utf-8-sig")
  rows = list(csv.DictReader(io.StringIO(text)))
  out = []
  for r in rows:
    url = (r.get("連結網址") or "").strip()
    name = (r.get("圖資名稱") or "").strip()
    if not url:
      continue
    path = os.path.join(cache, re.sub(r"[^\w.\-]", "_", name) + ".zip")
    if not os.path.exists(path):
      log(f"下載 {name} ({url})")
      _download_file(url, path, timeout=600, retries=2)
    out.append(path)
  return out


def main(argv=None) -> int:
  ap = argparse.ArgumentParser(description="tw_roads 道路點地面高程（DTM 20 m）")
  ap.add_argument("--roads", help="tw_roads.bin.gz（--download-only 時可省略）")
  ap.add_argument("--dtm-dir", help="DTM zip / 檔案資料夾")
  ap.add_argument("--download", action="store_true", help="從 data.gov.tw 178729（或 --dtm-release-url）下載")
  ap.add_argument("--download-only", action="store_true", help="僅下載 DTM 檔至 --cache 目錄後結束（台灣本機打包用）")
  ap.add_argument(
    "--dtm-release-url",
    default=os.environ.get("DTM_RELEASE_URL", "").strip(),
    help="選填：自託管 DTM 壓縮包 URL（.tar.gz / .zip，例如 GitHub Release dtm-base）",
  )
  ap.add_argument("--cache", default="dtm_cache")
  ap.add_argument("--out", default=None, help="預設與 --roads 同目錄的 tw_roads_ground.bin.gz")
  a = ap.parse_args(argv)

  if a.download_only:
    paths = download_all(a.cache, release_url=a.dtm_release_url)
    log(f"下載完成：共 {len(paths)} 個 DTM 檔案，位於 {a.cache}/")
    return 0 if paths else 1

  if not a.roads:
    ap.error("需要 --roads（或使用 --download-only）")

  lat, lon, sha4 = read_points(a.roads)
  ground = np.full(len(lat), NO_GROUND, dtype=np.int16)
  if a.download:
    paths = download_all(a.cache, release_url=a.dtm_release_url)
  elif a.dtm_dir:
    paths = sorted(os.path.join(a.dtm_dir, f) for f in os.listdir(a.dtm_dir))
  else:
    ap.error("需要 --dtm-dir 或 --download")
  log(f"道路點 {len(lat)}，DTM 檔 {len(paths)}")
  sample(lat, lon, ground, iter_dtm_files(paths), make_transformers())
  known = int((ground != NO_GROUND).sum())
  out = a.out or os.path.join(os.path.dirname(os.path.abspath(a.roads)), "tw_roads_ground.bin.gz")
  raw = b"TWGH" + struct.pack("<HHI", 1, 0, len(lat)) + sha4 + ground.astype("<i2").tobytes()
  with open(out, "wb") as f:
    f.write(gzip.compress(raw, 9, mtime=0))
  log(f"完成：{out}，有高程的點 {known}/{len(lat)}（{known / max(1, len(lat)) * 100:.1f}%）")
  return 0 if known > 0 else 1


if __name__ == "__main__":
  sys.exit(main())
