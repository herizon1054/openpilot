#!/usr/bin/env bash
# 由這個資料夾的 Go 原始碼重編執行檔（需要 Go 1.22 以上）。用法：./build.sh [arm64|amd64]
set -e
ARCH="${1:-arm64}"
cd "$(dirname "$0")/.."
CGO_ENABLED=0 GOOS=linux GOARCH="$ARCH" go build -trimpath -buildvcs=false \
  -ldflags="-s -w -X main.Version=8462164-dp1" -o "prebuilt/osm_mapd-linux-$ARCH" ./cmd/osm_mapd
sha256sum "prebuilt/osm_mapd-linux-$ARCH"
