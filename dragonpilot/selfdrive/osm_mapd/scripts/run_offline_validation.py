#!/usr/bin/env python3
"""離線驗證腳本：驗證範例圖磚、GPS 軌跡（CSV/GPX）、預期斷言與曲率／方向解析演算法。

不依賴 Go 工具鏈亦可在 Python 環境快速自我驗證專案資料完整性。
Author: Candy
"""

from __future__ import annotations

import csv
import json
import xml.etree.ElementTree as ET
from pathlib import Path

from build_osm_tiles import parse_maxspeed_mps, signed_menger_curvature
from build_speed_cameras import deduplicate_cameras
from npa_parse import parse_direction

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
  # 1. 驗證 config/regions.json
  regions = json.loads((ROOT / "config" / "regions.json").read_text(encoding="utf-8"))
  assert len(regions["regions"]) >= 4, "全球分區表不應少於 4 個區域"

  # 2. 驗證範例圖磚
  tile_path = ROOT / "testdata" / "sample_tile_22.50_120.25.json"
  tile = json.loads(tile_path.read_text(encoding="utf-8"))
  assert len(tile["ways"]) >= 3, "範例圖磚應至少包含 3 條接續路段"
  assert any(f["kind"] == "traffic_signals" for f in tile["features"]), "缺少紅綠燈特徵"
  assert any(f["kind"] == "stop" for f in tile["features"]), "缺少停止牌特徵"
  assert len(tile["cameras"]) >= 1, "缺少測速照相範例點"

  # 3. 驗證 CSV 與 GPX 軌跡點數一致
  with (ROOT / "testdata" / "sample_track_kaohsiung.csv").open(encoding="utf-8") as f:
    csv_rows = list(csv.DictReader(f))
  gpx_root = ET.parse(ROOT / "testdata" / "sample_track_kaohsiung.gpx").getroot()
  gpx_pts = gpx_root.findall(".//{http://www.topografix.com/GPX/1/1}trkpt")
  assert len(csv_rows) == len(gpx_pts) and len(csv_rows) >= 8, "CSV 與 GPX 軌跡點數需一致且 >= 8 幀"

  # 4. 驗證速限解析、警政署中文方向解析與去重邏輯
  spd, est = parse_maxspeed_mps("110", "motorway")
  assert abs(spd - 110.0 / 3.6) < 0.01 and not est
  assert parse_direction("北上")["headings"] == [0.0]
  assert parse_direction("北向南")["headings"] == [180.0]
  assert parse_direction("南向北")["headings"] == [0.0]
  assert parse_direction("東向西")["headings"] == [270.0]
  assert parse_direction("西向東")["headings"] == [90.0]
  assert parse_direction("雙向")["bidir"] is True
  dedup = deduplicate_cameras(
    [{"id": "npa_1", "lat": 22.735, "lon": 120.320}],
    [{"id": "osm_1", "lat": 22.73505, "lon": 120.32005}],
  )
  assert len(dedup) == 1, "35m 內重複測速點應成功去重"

  # 5. 驗證曲率符號（左彎為正）
  k = signed_menger_curvature((22.7000, 120.2990), (22.7000, 120.3000), (22.7008, 120.3008))
  assert k > 0.0, f"左彎曲率應為正值，實際: {k}"

  print("[OK] 所有離線資料格式、軌跡檔案與核心演算法驗證通過！")


if __name__ == "__main__":
  main()
