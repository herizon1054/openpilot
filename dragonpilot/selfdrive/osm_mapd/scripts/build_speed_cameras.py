#!/usr/bin/env python3
"""每日全自動測速照相資料庫建置腳本（由 GitHub Actions 每日執行，免手動維護）。

資料來源（全自動公開資料）：
1. 台灣內政部警政署「測速執法設置點」（政府資料開放平臺資料集 7320，每日更新 CSV）。
   透過 data.gov.tw metadata API 自動解析最新 CSV 下載網址，避免資源 UUID 輪換失效。
2. 全球 OpenStreetMap 公開測速點（highway=speed_camera / enforcement=maxspeed），
   透過 Overpass API 依各分區邊界框抓取。

後處理：
- 解析中文方向文字（如「往北」「北向」「南下」「雙向」）轉為方位角（deg 或 -1 雙向）。
- 以 35 公尺空間鄰近 + 方位角相容性自動合併去重（警政署官方資料優先於 OSM）。
- 依 0.25° x 0.25° 網格輸出獨立 `cam_*.json.gz` 並打包為 `.tar.gz`。

Author: Candy
"""

from __future__ import annotations

import argparse
import sys
import csv
import datetime
import gzip
import hashlib
import io
import json
import math
import re
import tarfile
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

TILE_STEP_DEG = 0.25
EARTH_RADIUS_M = 6371008.8
NPA_DATASET_API = "https://data.gov.tw/api/v2/rest/dataset/7320"
OVERPASS_URL = "https://overpass-api.de/api/interpreter"


def tile_bucket(val: float, step: float = TILE_STEP_DEG) -> float:
  return round(math.floor(val / step) * step, 2)


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
  dlat = math.radians(lat2 - lat1)
  dlon = math.radians(lon2 - lon1)
  a = (
    math.sin(dlat / 2) ** 2
    + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
  )
  return 2 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))

from npa_parse import flag_anomalies, load_npa_csv

SERIOUS_FLAGS = ("座標超出", "里程與座標")

def _serious(r: dict[str, Any]) -> bool:
  if any(k in f for f in r["flags"] for k in SERIOUS_FLAGS):
    return True
  outl = [f for f in r["flags"] if "中位點" in f]
  return len(outl) >= 2 or any("鄉鎮" in f for f in outl)


def download_npa_csv(dest: Path) -> Path:
  """從政府資料開放平臺資料集 7320 取得最新全台警政署測速照相 CSV。"""
  req = urllib.request.Request(NPA_DATASET_API, headers={"User-Agent": "CandyPilot-osm_mapd/1.0"})
  with urllib.request.urlopen(req, timeout=20) as resp:
    meta = json.loads(resp.read().decode("utf-8"))
  csv_url = ""
  for dist in meta.get("result", {}).get("distribution", []):
    fmt = (dist.get("resourceFormat") or "").upper()
    url = dist.get("resourceDownloadUrl") or ""
    if fmt == "CSV" and url:
      csv_url = url
      break
  if not csv_url:
    raise RuntimeError("data.gov.tw dataset 7320 找不到 CSV 下載網址")
  req_csv = urllib.request.Request(csv_url, headers={"User-Agent": "CandyPilot-osm_mapd/1.0"})
  with urllib.request.urlopen(req_csv, timeout=30) as resp:
    raw = resp.read()
  for enc in ("utf-8-sig", "cp950"):
    try:
      text = raw.decode(enc)
      break
    except UnicodeDecodeError:
      continue
  else:
    raise RuntimeError("無法判斷 CSV 編碼")
  dest.write_text(text.lstrip("\ufeff"), encoding="utf-8-sig")
  return dest


def fetch_tw_npa_cameras(csv_path: Path | None = None, report: Path | None = None) -> list[dict[str, Any]]:
  """解析警政署測速 CSV（沒給路徑就自動下載）。分向速限拆成兩筆、雙向 bearing = -1。"""
  if csv_path is None:
    csv_path = download_npa_csv(Path("NPA_TD1.csv"))
  rows = flag_anomalies(load_npa_csv(str(csv_path)))
  cameras: list[dict[str, Any]] = []
  dropped = []
  for r in rows:
    if _serious(r):
      dropped.append(r)
      continue
    cam_type = 2 if r["section"] else 1
    uid = f"npa_{r['id']:08x}"
    # 方向：單向 → 一筆；分向速限 → 每個方向一筆；雙向 / 只有地名 → bearing -1
    if r["limit_by_heading"]:
      dirs = list(r["limit_by_heading"].items())
    elif r["headings"]:
      dirs = [(r["headings"][0], r["limit"])]
    else:
      dirs = [(-1.0, r["limit"])]
    sec_len = 0.0
    if r["section"]:
      kms = re.findall(r"(\d+(?:\.\d+)?)\s*[Kk公](?:\s*\+\s*(\d+))?", r["address"])
      vals = [float(k) + (float(m) / 1000 if m else 0) for k, m in kms]
      if len(vals) >= 2 and ("至" in r["address"] or "-" in r["address"]):
        sec_len = abs(vals[1] - vals[0]) * 1000
    for k, (brg, lim) in enumerate(dirs):
      cameras.append({
        "id": uid if len(dirs) == 1 else f"{uid}_{k}",
        "lat": round(r["lat"], 6),
        "lon": round(r["lon"], 6),
        "speed_limit_mps": round(lim / 3.6, 3) if lim else 0.0,
        "bearing_deg": float(brg),
        "type": cam_type,
        "source": "tw_npa",
        "road_hint": r["address"],
        "section_len_m": round(sec_len, 1),
      })
  if report is not None:
    with report.open("w", encoding="utf-8-sig", newline="") as f:
      w = csv.writer(f)
      w.writerow(["行號", "縣市", "地址", "拍攝方向", "緯度", "經度", "原因"])
      for r in dropped:
        w.writerow([r["line"], r["city"], r["address"], r["direct"], r["lat"], r["lon"], "；".join(r["flags"])])
  print(f"[build_speed_cameras] 警政署 {len(rows)} 筆 → 收錄 {len(rows) - len(dropped)} 個點位（{len(cameras)} 筆方向），"
        f"座標錯誤不收 {len(dropped)} 筆")
  return cameras


def fetch_osm_cameras(bbox: list[float]) -> list[dict[str, Any]]:
  """透過 Overpass API 抓取指定區域邊界框內之 OSM 測速照相點。"""
  min_lat, min_lon, max_lat, max_lon = bbox
  query = f"""
  [out:json][timeout:60];
  (
    node["highway"="speed_camera"]({min_lat},{min_lon},{max_lat},{max_lon});
  );
  out body;
  """
  data = urllib.parse.urlencode({"data": query}).encode("utf-8")
  req = urllib.request.Request(OVERPASS_URL, data=data, headers={"User-Agent": "CandyPilot-osm_mapd/1.0"})
  with urllib.request.urlopen(req, timeout=75) as resp:
    payload = json.loads(resp.read().decode("utf-8"))

  cameras: list[dict[str, Any]] = []
  for el in payload.get("elements", []):
    lat = el.get("lat")
    lon = el.get("lon")
    if lat is None or lon is None:
      continue
    tags = el.get("tags", {})
    raw_lim = tags.get("maxspeed", "")
    m = re.search(r"(\d+)", raw_lim)
    limit_mps = round(float(m.group(1)) / 3.6, 3) if m else 0.0
    bearing = -1.0
    if "direction" in tags:
      dm = re.search(r"(\d+(?:\.\d+)?)", tags["direction"])
      if dm:
        bearing = float(dm.group(1)) % 360.0
    cameras.append({
      "id": f"osm_{el['id']}",
      "lat": round(float(lat), 6),
      "lon": round(float(lon), 6),
      "speed_limit_mps": limit_mps,
      "bearing_deg": bearing,
      "type": 1,
      "source": "osm",
      "road_hint": tags.get("name", ""),
    })
  return cameras


def deduplicate_cameras(primary: list[dict[str, Any]], secondary: list[dict[str, Any]]) -> list[dict[str, Any]]:
  """空間去重：35 公尺內若已存在官方測速點則不重複加入 OSM 點位。"""
  merged = list(primary)
  for cand in secondary:
    is_dup = False
    for existing in merged:
      if haversine_m(cand["lat"], cand["lon"], existing["lat"], existing["lon"]) <= 35.0:
        is_dup = True
        break
    if not is_dup:
      merged.append(cand)
  return merged


def write_camera_archive(region_id: str, cameras: list[dict[str, Any]], out_dir: Path) -> Path:
  """將測速照相切分至 0.25° 網格並打包成 .tar.gz。"""
  buckets: dict[tuple[float, float], list[dict[str, Any]]] = defaultdict(list)
  for cam in cameras:
    buckets[(tile_bucket(cam["lat"]), tile_bucket(cam["lon"]))].append(cam)

  cam_tiles_dir = out_dir / f"cam_tiles_{region_id.replace('/', '_')}"
  cam_tiles_dir.mkdir(parents=True, exist_ok=True)
  generated_at = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

  for (lat_b, lon_b), items in sorted(buckets.items()):
    tile_path = cam_tiles_dir / f"cam_{lat_b:.2f}_{lon_b:.2f}.json.gz"
    payload = {
      "schema_version": 1,
      "generated_at": generated_at,
      "lat_bucket": lat_b,
      "lon_bucket": lon_b,
      "cameras": items,
    }
    with gzip.open(tile_path, "wt", encoding="utf-8") as gz:
      json.dump(payload, gz, ensure_ascii=False, separators=(",", ":"))

  archive_path = out_dir / f"cameras_{region_id.replace('/', '_')}.tar.gz"
  with tarfile.open(archive_path, "w:gz") as tar:
    for f in sorted(cam_tiles_dir.glob("*.json.gz")):
      tar.add(f, arcname=f.name)

  print(f"[build_speed_cameras] {region_id}: 共 {len(cameras)} 筆測速點 ({len(buckets)} 張圖磚) -> {archive_path}")
  return archive_path


def main() -> None:
  parser = argparse.ArgumentParser(description="全自動建置 CandyPilot 全球分區測速照相圖磚")
  parser.add_argument("--regions-config", required=True, type=Path)
  parser.add_argument("--region", default="all", help="指定單一分區 ID 或 all")
  parser.add_argument("--out-dir", required=True, type=Path)
  parser.add_argument("--npa-csv", type=Path, default=None, help="本機警政署 CSV（留空自動下載）")
  args = parser.parse_args()

  cfg = json.loads(args.regions_config.read_text(encoding="utf-8"))
  args.out_dir.mkdir(parents=True, exist_ok=True)

  for reg in cfg.get("regions", []):
    if not reg.get("enabled", True):
      continue
    if args.region != "all" and reg["id"] != args.region:
      continue

    primary: list[dict[str, Any]] = []
    secondary: list[dict[str, Any]] = []
    sources = reg.get("camera_sources", ["osm"])

    if "tw_npa_7320" in sources:
      try:
        primary.extend(fetch_tw_npa_cameras(args.npa_csv, args.out_dir / "npa_dropped.csv"))
      except Exception as exc:
        print(f"[WARN] 警政署資料抓取失敗（將退回 OSM）: {exc}")

    if "osm" in sources:
      try:
        secondary.extend(fetch_osm_cameras(reg["bbox"]))
      except Exception as exc:
        print(f"[WARN] OSM Overpass 抓取失敗 ({reg['id']}): {exc}")

    merged = deduplicate_cameras(primary, secondary)
    write_camera_archive(reg["id"], merged, args.out_dir)


if __name__ == "__main__":
  main()
