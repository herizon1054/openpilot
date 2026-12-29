#!/usr/bin/env python3
"""OSM (.osm.pbf) 全球分區切片與特徵提取建置腳本（每週由 GitHub Actions 執行）。

功能：
1. 使用 pyosmium 串流解析 Geofabrik 區域 `.osm.pbf`（低記憶體佔用）。
2. 提取所有可通行道路（motorway ~ residential / unclassified / service）：
   - 路名（優先 name:zh-Hant -> name -> ref）
   - 道路編號（ref）
   - 速限（正規化為 m/s，支援 km/h、mph、none 與依道路等級推估）
   - 單行道方向（oneway）與車道數（lanes）
   - 預計算每一節點之有號 Menger 曲率（1/m）
3. 提取交通管制節點特徵：
   - 紅綠燈（highway=traffic_signals）
   - 停止牌（highway=stop）
4. 依 0.25° x 0.25° 空間網格切片輸出 `.json.gz` 圖磚，並打包成 `.tar.gz` 供 GitHub Releases 託管。

Author: Candy
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import json
import math
import re
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Any

EARTH_RADIUS_M = 6371008.8
TILE_STEP_DEG = 0.25

# 納入切片之可通行道路等級
DRIVABLE_HIGHWAYS = {
  "motorway",
  "motorway_link",
  "trunk",
  "trunk_link",
  "primary",
  "primary_link",
  "secondary",
  "secondary_link",
  "tertiary",
  "tertiary_link",
  "unclassified",
  "residential",
  "living_street",
}

# 若 OSM 未標註 maxspeed 時的保守推估速限（km/h）
DEFAULT_SPEED_KMH = {
  "motorway": 100.0,
  "motorway_link": 50.0,
  "trunk": 80.0,
  "trunk_link": 40.0,
  "primary": 60.0,
  "primary_link": 40.0,
  "secondary": 50.0,
  "secondary_link": 35.0,
  "tertiary": 40.0,
  "tertiary_link": 30.0,
  "unclassified": 40.0,
  "residential": 30.0,
  "living_street": 20.0,
}

SPEED_RE = re.compile(r"(\d+(?:\.\d+)?)")


def tile_bucket(val: float, step: float = TILE_STEP_DEG) -> float:
  return round(math.floor(val / step) * step, 2)


def parse_maxspeed_mps(raw: str | None, highway: str, default_unit: str = "kmh") -> tuple[float, bool]:
  """解析 OSM maxspeed 標籤並統一轉為 m/s，回傳 (speed_mps, is_estimated)。"""
  if raw:
    s = raw.strip().lower()
    if s == "none":
      return 145.0 / 3.6, False  # 比照上游 mapd，無速限路段設為 145 km/h
    m = SPEED_RE.search(s)
    if m:
      val = float(m.group(1))
      if "mph" in s or (default_unit == "mph" and "km" not in s):
        return round(val * 0.44704, 3), False
      return round(val / 3.6, 3), False

  est_kmh = DEFAULT_SPEED_KMH.get(highway, 40.0)
  return round(est_kmh / 3.6, 3), True


def parse_oneway(tags: dict[str, str], highway: str) -> int:
  ow = (tags.get("oneway") or "").strip().lower()
  if ow in ("yes", "true", "1"):
    return 1
  if ow in ("-1", "reverse"):
    return -1
  if ow in ("no", "false", "0"):
    return 0
  # 高速公路與匝道在 OSM 預設為單行道
  if highway in ("motorway", "motorway_link") or tags.get("junction") == "roundabout":
    return 1
  return 0


def signed_menger_curvature(p1: tuple[float, float], p2: tuple[float, float], p3: tuple[float, float]) -> float:
  """以局部切平面計算三點有號 Menger 曲率 (1/m)，正=左彎、負=右彎。"""
  ref_lat, ref_lon = p2
  cos_lat = math.cos(math.radians(ref_lat))
  x1 = math.radians(p1[1] - ref_lon) * EARTH_RADIUS_M * cos_lat
  y1 = math.radians(p1[0] - ref_lat) * EARTH_RADIUS_M
  x3 = math.radians(p3[1] - ref_lon) * EARTH_RADIUS_M * cos_lat
  y3 = math.radians(p3[0] - ref_lat) * EARTH_RADIUS_M

  a = math.hypot(x1, y1)
  b = math.hypot(x3, y3)
  c = math.hypot(x3 - x1, y3 - y1)
  if a < 0.5 or b < 0.5 or c < 0.5:
    return 0.0
  cross = (-x1) * y3 - (-y1) * x3
  k = (2.0 * cross) / (a * b * c)
  k = max(-0.2, min(0.2, k))
  return round(k, 6)


def attach_curvatures(nodes: list[dict[str, Any]]) -> None:
  """為一條道路的所有節點填入預計算曲率。"""
  n = len(nodes)
  if n < 3:
    return
  for i in range(1, n - 1):
    nodes[i]["curvature"] = signed_menger_curvature(
      (nodes[i - 1]["lat"], nodes[i - 1]["lon"]),
      (nodes[i]["lat"], nodes[i]["lon"]),
      (nodes[i + 1]["lat"], nodes[i + 1]["lon"]),
    )


def _feature_direction(tags: Any) -> str:
  d = (tags.get("traffic_signals:direction") or tags.get("direction") or "").strip().lower()
  return d if d in ("forward", "backward") else ""


def build_from_pbf(pbf_path: Path, region_id: str, out_dir: Path, default_unit: str) -> Path:
  """使用 pyosmium 解析 .osm.pbf 並產出 0.25° 網格圖磚與 .tar.gz 壓縮包。"""
  import osmium  # type: ignore[import-not-found]

  tiles_ways: dict[tuple[float, float], list[dict[str, Any]]] = defaultdict(list)
  tiles_features: dict[tuple[float, float], list[dict[str, Any]]] = defaultdict(list)

  class OSMExtractor(osmium.SimpleHandler):
    def node(self, n: Any) -> None:
      hw = n.tags.get("highway")
      if hw not in ("traffic_signals", "stop"):
        return
      if not n.location.valid():
        return
      lat = round(n.location.lat, 6)
      lon = round(n.location.lon, 6)
      key = (tile_bucket(lat), tile_bucket(lon))
      tiles_features[key].append({
        "node_id": int(n.id),
        "kind": hw,
        "lat": lat,
        "lon": lon,
        "direction": _feature_direction(n.tags),
      })

    def way(self, w: Any) -> None:
      hw = w.tags.get("highway")
      if hw not in DRIVABLE_HIGHWAYS:
        return
      nodes: list[dict[str, Any]] = []
      min_lat, max_lat = 90.0, -90.0
      min_lon, max_lon = 180.0, -180.0
      for nd in w.nodes:
        if not nd.location.valid():
          continue
        lat = round(nd.location.lat, 6)
        lon = round(nd.location.lon, 6)
        nodes.append({"id": int(nd.ref), "lat": lat, "lon": lon, "curvature": 0.0})
        min_lat = min(min_lat, lat)
        max_lat = max(max_lat, lat)
        min_lon = min(min_lon, lon)
        max_lon = max(max_lon, lon)
      if len(nodes) < 2:
        return

      attach_curvatures(nodes)
      tags = {t.k: t.v for t in w.tags}
      name = tags.get("name:zh-Hant") or tags.get("name") or tags.get("ref") or ""
      maxspeed_mps, is_est = parse_maxspeed_mps(tags.get("maxspeed"), hw, default_unit)
      lanes = 0
      if "lanes" in tags:
        m = SPEED_RE.search(tags["lanes"])
        if m:
          lanes = min(16, int(float(m.group(1))))

      try:
        layer = max(-5, min(5, int(tags.get("layer") or 0)))
      except ValueError:
        layer = 0
      way_obj = {
        "id": int(w.id),
        "name": name,
        "ref": tags.get("ref", ""),
        "highway": hw,
        "maxspeed_mps": maxspeed_mps,
        "maxspeed_estimated": is_est,
        "oneway": parse_oneway(tags, hw),
        "lanes": lanes,
        "layer": layer,
        "bridge": tags.get("bridge") not in (None, "no"),
        "tunnel": tags.get("tunnel") not in (None, "no"),
        "bbox": {
          "min_lat": min_lat,
          "min_lon": min_lon,
          "max_lat": max_lat,
          "max_lon": max_lon,
        },
        "nodes": nodes,
      }

      # 若路段跨越網格邊界，同步寫入起終點與所有經過之網格確保無縫跨圖磚查詢
      touched_keys = {(tile_bucket(nd["lat"]), tile_bucket(nd["lon"])) for nd in nodes}
      for k in touched_keys:
        tiles_ways[k].append(way_obj)

  handler = OSMExtractor()
  # locations=True 讓 pyosmium 自動於解析 way 時填入節點座標
  handler.apply_file(str(pbf_path), locations=True)

  tiles_dir = out_dir / "tiles"
  tiles_dir.mkdir(parents=True, exist_ok=True)
  generated_at = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

  all_keys = set(tiles_ways.keys()) | set(tiles_features.keys())
  for lat_b, lon_b in sorted(all_keys):
    payload = {
      "schema_version": 1,
      "region_id": region_id,
      "generated_at": generated_at,
      "lat_bucket": lat_b,
      "lon_bucket": lon_b,
      "step_deg": TILE_STEP_DEG,
      "ways": tiles_ways.get((lat_b, lon_b), []),
      "features": tiles_features.get((lat_b, lon_b), []),
    }
    tile_path = tiles_dir / f"tile_{lat_b:.2f}_{lon_b:.2f}.json.gz"
    with gzip.open(tile_path, "wt", encoding="utf-8") as gz:
      json.dump(payload, gz, ensure_ascii=False, separators=(",", ":"))

  safe_region = region_id.replace("/", "_")
  archive_path = out_dir / f"roads_{safe_region}.tar.gz"
  with tarfile.open(archive_path, "w:gz") as tar:
    for f in sorted(tiles_dir.glob("*.json.gz")):
      tar.add(f, arcname=f.name)

  print(f"[build_osm_tiles] 完成 {region_id}: 共 {len(all_keys)} 張圖磚 -> {archive_path}")
  return archive_path


def main() -> None:
  parser = argparse.ArgumentParser(description="建置 CandyPilot osm_mapd 全球分區 OSM 圖磚")
  parser.add_argument("--pbf", required=True, type=Path, help="輸入 .osm.pbf 路徑")
  parser.add_argument("--region", required=True, help="分區 ID（例如 asia/taiwan）")
  parser.add_argument("--out-dir", required=True, type=Path, help="輸出目錄")
  parser.add_argument("--unit", default="kmh", choices=["kmh", "mph"], help="區域預設速限單位")
  args = parser.parse_args()
  build_from_pbf(args.pbf, args.region, args.out_dir, args.unit)


if __name__ == "__main__":
  main()
