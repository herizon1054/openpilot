#!/usr/bin/env python3
"""自動產生 GitHub Releases 用的 manifest.json（含地區名稱、Commit、更新時間、檔案大小、版本號與 SHA256 校驗碼）。

Author: Candy
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import subprocess
from pathlib import Path


def sha256_file(path: Path) -> str:
  h = hashlib.sha256()
  with path.open("rb") as f:
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
      h.update(chunk)
  return h.hexdigest()


def region_id_from_filename(filename: str, prefix: str) -> str:
  stem = filename
  if stem.startswith(prefix):
    stem = stem[len(prefix):]
  if stem.endswith(".tar.gz"):
    stem = stem[:-7]
  return stem


def resolve_commit(explicit_commit: str) -> str:
  if explicit_commit:
    return explicit_commit[:7]
  env_sha = os.environ.get("GITHUB_SHA", "").strip()
  if env_sha:
    return env_sha[:7]
  try:
    out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    if out:
      return out
  except Exception:
    pass
  return ""


def load_region_names(regions_config: Path | None) -> dict[str, str]:
  if regions_config is None or not regions_config.is_file():
    return {}
  try:
    cfg = json.loads(regions_config.read_text(encoding="utf-8"))
    return {
      str(r["id"]): str(r.get("name", r["id"]))
      for r in cfg.get("regions", [])
      if isinstance(r, dict) and r.get("id")
    }
  except Exception:
    return {}


def main() -> None:
  parser = argparse.ArgumentParser(description="產生 osm_mapd GitHub Releases manifest.json")
  parser.add_argument("--artifacts-dir", required=True, type=Path)
  parser.add_argument("--prefix", required=True, help="檔名前綴（roads_、ground_ 或 cameras_）")
  parser.add_argument("--repo", required=True, help="GitHub Repo（例如 Candy0707/osm_mapd）")
  parser.add_argument("--release-tag", required=True, help="Release Tag（maps-latest / cameras-latest）")
  parser.add_argument("--output", required=True, type=Path)
  parser.add_argument("--regions-config", type=Path, default=None, help="選填：config/regions.json 路徑（附加地區顯示名稱）")
  parser.add_argument("--commit", default="", help="選填：建置對應之 Git Commit（預設自動讀取 GITHUB_SHA 或 HEAD）")
  args = parser.parse_args()

  now_utc = datetime.datetime.now(datetime.timezone.utc)
  generated_at = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
  version = now_utc.strftime("%Y%m%d")
  commit = resolve_commit(args.commit.strip())
  region_names = load_region_names(args.regions_config)
  artifacts = []

  for f in sorted(args.artifacts_dir.glob(f"{args.prefix}*.tar.gz")):
    region_id = region_id_from_filename(f.name, args.prefix)
    artifacts.append({
      "region_id": region_id,
      "name": region_names.get(region_id, region_id),
      "filename": f.name,
      "download_url": f"https://github.com/{args.repo}/releases/download/{args.release_tag}/{f.name}",
      "sha256": sha256_file(f),
      "size_bytes": f.stat().st_size,
      "version": version,
      "commit": commit,
      "updated_at": generated_at,
    })

  manifest = {
    "schema_version": 1,
    "maintainer": "Candy",
    "generated_at": generated_at,
    "release_tag": args.release_tag,
    "commit": commit,
    "artifacts": artifacts,
  }
  args.output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
  print(f"[generate_manifest] 已輸出 {args.output}（共 {len(artifacts)} 個區域包）")


if __name__ == "__main__":
  main()
