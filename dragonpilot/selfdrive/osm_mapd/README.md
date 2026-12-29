# osm_mapd — CandyPilot 全球離線 OSM 地圖、測速照相與即時路況守護程式

> **作者 / 署名**：Candy
> **目標系統**：CandyPilot（openpilot / sunnypilot 分支）
> **子模組掛載路徑**：`openpilot/sunnypilot/osm_mapd/`
> **車機端實作語言**：Go（靜態連結 Linux ARM64 單一執行檔，單執行緒無鎖幀頻調度，極低 CPU 與記憶體佔用）

---

## 專案簡介

`osm_mapd` 是專為 **CandyPilot** 打造的輕量化車載地圖引擎，定位為上游 `pfeiferj/mapd` 的強化替代方案。採用**單執行緒主迴圈 + 幀頻統一調度（零獨立執行緒、零 Mutex 鎖）**，徹底避免死鎖，並完整支援台灣與全球道路環境所需的關鍵特徵：

- **TWRD 單檔 `mmap` 圖資 + 內政部 20m DTM 地面高程**：台灣分區由 GitHub Actions 每週建置 `tw_roads.bin.gz` 與 `tw_roads_ground.bin.gz` 並打包發佈至 GitHub Releases（不內建於程式碼倉庫）；車機自動下載後以 `mmap` 映射並依幀頻預載 2.5 km 視窗，跨區零卡頓。
- **高架／平面單幀即時判別**：結合道路連續性、`Way.Layer/Bridge/Tunnel`、內政部 DTM 直接高度差（`gps.Altitude - groundM`，受 `verticalAccuracy` 精度把關，不做一般平面偏差校正），以及 `GpsLocationIns` 的 `deltaAlt15s`（過去 15 秒海拔變化）、`roadGradePct`、`pitchDeg`、`gpsDropoutSec` 與 `positionError`，單幀立即解除上下重疊歧義。
- **完整 OSM 離線特徵與精準前方展開**：路名（`roadName`）、道路編號（`ref`）、紅綠燈（`traffic_signals`）、停止牌（`stop`）、當前速限、下一個速限（含距離）、修正 T 字路口中間節點展開不倒退，以及每 `1m` 重取樣 / `±10m` 弦長曲率（保留 S 彎特徵）。
- **全自動綁定道路測速照相**：每日由 GitHub Actions 自動抓取台灣內政部警政署開放資料（精準方向解析）與全球 OSM `speed_camera` 合併去重；車機端將測速點吸附至對應道路層，行駛高架時不誤報下方平面測速點。
- **免金鑰即時路況**：車機端依幀頻輪詢免費公開路況（警廣雙來源 + 高公局 1968 TISV LiveEvents / 1min / CMS / News / VD），斷網時短逾時自動降級，不影響離線地圖運作。
- **無縫銜接 CandyPilot IPC**：透過根目錄 `osm_mapd_launcher.py` 訂閱 `gpsLocationIns` 並發佈巢狀 Cap'n Proto `liveMapDataSP`（`msgq`）與 `Params` 狀態。

---

## 目錄結構

```text
osm_mapd/
├── README.md                          # 本說明文件
├── Makefile                           # 本地建置、ARM64 交叉編譯、測試指令
├── go.mod                             # Go 模組設定
├── osm_mapd_launcher.py               # CandyPilot manager 啟動與 cereal 橋接器
├── docs/
│   ├── ARCHITECTURE_AND_PLAN.md       # 完整架構設計、演算法與自動化流程規劃（署名 Candy）
│   └── CANDYPILOT_INTEGRATION.md      # CandyPilot 子模組掛載、Cap'n Proto 與啟動整合指南（署名 Candy）
├── config/
│   └── regions.json                   # 全球分區切片與 Geofabrik 來源註冊表
├── cmd/
│   ├── osm_mapd/main.go               # 車機端主常駐程式（單執行緒 10 Hz 幀頻統一調度）
│   └── tracktest/main.go              # 標準離線 GPS 軌跡回放與斷言測試工具
├── internal/
│   ├── types/types.go                 # 核心資料結構定義（含完整 GpsLocationIns 與 LiveMapDataSP）
│   ├── geo/                           # Haversine、點線投影、航向濾波、Menger 曲率計算
│   ├── twrd/                          # TWRD 單檔 mmap 讀取器與幀預載視窗來源（無鎖）
│   ├── tile/                          # 0.25° 網格圖磚格式、測速圖磚與無鎖 LRU 載入器
│   ├── matcher/                       # 即時道路匹配、單幀高架/平面判別、前方 1200m 路網展開
│   ├── traffic/                       # 公開免金鑰即時路況引擎（幀頻輪替、無鎖）
│   ├── updater/                       # GitHub Releases manifest.json 與 SHA256 自動更新器
│   └── ipc/                           # Params 讀寫與無鎖短逾時 Unix Socket 橋接層
├── scripts/
│   ├── build_osm_tiles.py             # OSM (.osm.pbf) 全球分區 0.25° 網格切片建置腳本
│   ├── build_tw_roads.py              # 台灣 TWRD 單檔二進位道路圖資建置腳本
│   ├── build_tw_ground.py             # 內政部 20m DTM 道路點地面高程（TWGH）建置腳本
│   ├── build_speed_cameras.py         # 每日全自動測速照相合併去重建置腳本
│   ├── npa_parse.py                   # 台灣警政署測速資料方向與異常座標解析模組
│   ├── generate_manifest.py           # GitHub Releases manifest.json 產生器
│   └── run_offline_validation.py      # 資料格式與演算法離線驗證腳本
├── testdata/                          # 高雄市區→國道1號模擬圖磚與 GPX/CSV/JSON 測試軌跡（不含大型 .bin.gz）
└── .github/workflows/
    ├── build-osm-maps.yml             # 每週自動建置全球分區 OSM 圖資（台灣含 TWRD + DTM）並發佈 Release
    ├── build-speed-cameras.yml        # 每日自動更新測速照相並發佈 Release
    └── build-release-binary.yml       # 自動測試與 Linux ARM64 執行檔編譯發佈
```

---

## 快速開始

### 1. 在開發機執行單元測試與離線軌跡測試

```bash
# 執行 Go 單元測試（TWRD 測試採記憶體合成資料，無需內建 .bin.gz）
make test

# 建置離線軌跡測試工具並跑高雄範例軌跡
make build-tracktest
./bin/tracktest \
  --tiles ./testdata \
  --track ./testdata/sample_track_kaohsiung.csv \
  --expect ./testdata/expected_kaohsiung.json
```

### 2. 交叉編譯 Comma 3 / 3X（Linux ARM64）靜態執行檔

```bash
make build-arm64
# 產出：bin/osm_mapd-linux-arm64（零外部動態函式庫依賴）
```

### 3. 作為 Git Submodule 掛載至 CandyPilot

```bash
cd /data/openpilot
git submodule add https://github.com/Candy0707/osm_mapd.git sunnypilot/osm_mapd
git submodule update --init --recursive
```

詳細的 Cap'n Proto 欄位對接、`process_config.py` 設定與架構規劃，請參閱：
- [架構與自動化流程完整規劃](./docs/ARCHITECTURE_AND_PLAN.md)
- [CandyPilot 整合與部署指南](./docs/CANDYPILOT_INTEGRATION.md)

---

*Signed by Candy*
