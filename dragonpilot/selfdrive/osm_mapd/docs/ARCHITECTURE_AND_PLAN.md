# CandyPilot `osm_mapd` 詳細架構規劃與自動化流程文件

- **作者 / 署名**：Candy
- **文件版本**：v2.0
- **目標專案**：CandyPilot（`openpilot/sunnypilot/osm_mapd/`）
- **適用硬體**：comma three / comma 3X（Qualcomm Snapdragon 845, Linux ARM64）

---

## 1. 設計目標與系統邊界

本模組旨在為 CandyPilot 提供一套**極低資源佔用、單執行緒無鎖、全球分區可擴充、資料全自動更新**的車載地圖與路況引擎，解決上游 `pfeiferj/mapd` 缺少紅綠燈、停止牌、高架平面判別、台灣測速照相與即時路況的問題。

### 核心需求對照表

| 需求項目 | 設計決策 | 技術依據 |
| :--- | :--- | :--- |
| 車機端實作語言 | **Go（靜態 ARM64 Binary，零 CGO）** | 無 Python GIL 與 GC 停頓，常駐記憶體極低，10 Hz 匹配 CPU 佔用 < 2% |
| 執行緒與並發模型 | **單執行緒主迴圈 + 幀頻統一調度** | 全程式零獨立 goroutine、零 Mutex 鎖，徹底避免鎖死與競態條件 |
| IPC 資料介面 | **Cap'n Proto (`msgq`) + `Params`** | 透過根目錄 `osm_mapd_launcher.py` 橋接 `gpsLocationIns` → `liveMapDataSP` |
| 離線圖資架構 | **台灣 TWRD 單檔 `mmap` + 全球 `0.25°` JSON 圖磚** | `tw_roads.bin.gz` + `tw_roads_ground.bin.gz` 由 GitHub Releases 下載（不內建於倉庫），2.5 km 視窗重建僅 3–13 ms |
| 高架／平面判別 | **連續性 + 內政部 20m DTM + `GpsLocationIns` 單幀即時判別** | 取消 3 票延遲；綜合 `gps.Altitude - groundM`（受 `verticalAccuracy` 把關）、`deltaAlt15s`、`roadGradePct`、`pitchDeg`、`gpsDropoutSec` 與 `positionError` |
| 道路曲率計算 | **每 `1m` 重取樣 + `±10m` 弦長有號 Menger 曲率** | 取消 10m 同號持續性濾波，保留連續 S 彎反折處的靈敏度 |
| 測速照相點 | **警政署方向修正 + 綁定道路層匹配** | 每日自動抓取警政署 + OSM 合併去重；依道路高度層與方向吸附至特定 Way，高架不誤報平面測速 |
| 即時路況 | **免金鑰公開資料（幀頻輪替）** | 警廣雙來源 + 高公局 1968（LiveEvents / 1min / CMS / News / VD），單次短逾時 4s、TTL 自動過期 |
| 離線測試工具 | **標準 GPS 軌跡回放 CLI (`tracktest`)** | 支援 GPX / CSV / JSON 軌跡與自動化回歸斷言 |

---

## 2. 系統總覽架構

```text
+===========================================================================+
|                         GitHub Actions 自動化管線                          |
|                                                                           |
|  [每週排程 build-osm-maps.yml]          [每日排程 build-speed-cameras.yml]  |
|   Geofabrik .osm.pbf + 內政部 20m DTM    台灣警政署 7320 (npa_parse) + OSM  |
|              │                                         │                  |
|              ▼                                         ▼                  |
|   build_osm_tiles.py + build_tw_roads.py    scripts/build_speed_cameras.py|
|   + build_tw_ground.py (TWRD + TWGH)        精準方向解析 + 去重 + 分區切片  |
|              │                                         │                  |
|              └────────────────────┬────────────────────┘                  |
|                                   ▼                                       |
|                     scripts/generate_manifest.py                          |
|                     產生 manifest.json + SHA256                            |
|                                   │                                       |
|                                   ▼                                       |
|                        GitHub Releases 託管                               |
|             (maps-latest / cameras-latest / bin-latest)                   |
+===================================│=======================================+
                                    │ HTTPS (依幀頻觸發下載，不內建於倉庫)
                                    ▼
+===========================================================================+
|              Comma 3 / 3X 車機端 (openpilot/sunnypilot/osm_mapd)           |
|                                                                           |
|  osm_mapd_launcher.py (cereal gpsLocationIns ⇄ /dev/shm Unix Socket)      |
|                                    │                                      |
|                                    ▼                                      |
|  ┌─────────────────────────────────────────────────────────────────────┐  |
|  │         Go Core Daemon（單執行緒主迴圈，10 Hz 幀頻統一調度）          │  |
|  │                                                                     │  |
|  │  每幀 (10 Hz)：                                                      │  |
|  │   1. Map Matcher（投影 + 航向 + 遲滯 + 重疊連續性 + 單幀高程/坡度判別） │  |
|  │   2. Upcoming Lookahead（1200m 展開，修正 T 字路口中間節點接續）      │  |
|  │      - 路名 / 速限 / 下一個速限 / 1m±10m 曲率與過彎速限              │  |
|  │      - 紅綠燈 / 停止牌 / 綁定道路測速照相 / 即時路況與車速            │  |
|  │   3. 立即回傳 liveMapDataSP                                          │  |
|  │                                                                     │  |
|  │  幀頻排程（全部於主迴圈內無鎖執行）：                                 │  |
|  │   - 每 10 幀 (~1s)     : TWRD 視窗預建 (>800m) / JSON 鄰格預載       │  |
|  │   - 每 50 幀 (~5s)     : 熱讀 Params 並寫入 OsmMapdLastStatus        │  |
|  │   - 每 200 幀 (~20s)   : 輪詢 1 個免金鑰路況來源（6 來源完整 120s）  │  |
|  │   - 600 / 216000 幀    : GitHub Releases 圖資與測速包 SHA256 同步    │  |
|  └─────────────────────────────────────────────────────────────────────┘  |
+===========================================================================+
```

---

## 3. 圖資格式與高架／平面判別設計

### 3.1 台灣 TWRD 單檔 `mmap` + 內政部 20m DTM（不內建，由 GitHub 下載）

- **`tw_roads.bin.gz`（TWRD v1）**：包含全台道路幾何、100 m 網格索引、`Layer / Bridge / Tunnel`、單行道與號誌標記。車機下載後自動解壓至 `tw_roads.<sha8>.bin` 並以 Linux `mmap` 映射，僅針對車輛周圍 2.5 km 視窗建立 `RoadTile`，偏離中心超過 800 m 時於 `frame % 10 == 0` 提前重建。
- **`tw_roads_ground.bin.gz`（TWGH v1）**：由 `scripts/build_tw_ground.py` 自內政部 20 m DTM（data.gov.tw 178729）取樣每個道路節點的地面高程（0.1 m 精度），與 `tw_roads.bin.gz` 一同打包進 `roads_asia_taiwan.tar.gz`。
- 若處於非台灣地區或尚未下載 TWRD，系統自動退回 `0.25° × 0.25°` JSON 圖磚（無鎖 LRU 快取，最多常駐 9 張）。

### 3.2 高架／平面單幀即時判別（`internal/matcher/height.go`）

當車輛位於高架與平面上下重疊路段（30 m 內、行進方向差 < 30°、高度層不同）且無法由道路連續性（共用節點）決定時：

1. **防誤判閘門**：若 `GpsLocationIns.positionError > 25 m`，代表 2D 定位飄移過大，暫不強制切層；若 `gpsDropoutSec > 10 s`，自動重置道路連續性信任。
2. **第一依據（內政部 DTM 直接高度差，不做一般平面 GPS 偏差校正）**：當 `verticalAccuracy <= 8.0 m`（或未填寫）時，直接計算 `h = gps.Altitude - groundM`：
   - `h > 5.0 m` → 單幀立即選定高架層（`Way.Level() > 0`）
   - `|h| < 2.5 m` → 單幀立即選定平面層（`Way.Level() <= 0`）
3. **第二依據（`GpsLocationIns` 匝道爬升／下降輔助）**：當無 DTM 資料或 `h` 落於 `2.5~5.0 m` 灰色地帶時，立即依過去 15 秒海拔變化與坡度判別：
   - `deltaAlt15s >= +4.5 m`（或 `>= +3.0 m` 且 `roadGradePct >= 2.0%` 或 `pitchDeg >= 1.5°`）→ 選定高架層
   - `deltaAlt15s <= -4.5 m`（或 `<= -3.0 m` 且 `roadGradePct <= -2.0%` 或 `pitchDeg <= -1.5°`）→ 選定平面層

---

*Signed by Candy*
