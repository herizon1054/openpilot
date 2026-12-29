# CandyPilot 整合與部署指南（`openpilot/sunnypilot/osm_mapd/`）

- **作者 / 署名**：Candy
- **掛載路徑**：`openpilot/sunnypilot/osm_mapd/`
- **訂閱訊息**：`gpsLocationIns`（`@0..@18` 完整慣導融合結構）
- **發佈訊息**：`liveMapDataSP`（巢狀 Cap'n Proto 結構 `@0..@14`）

---

## 1. 建立獨立 GitHub 倉庫並掛載為子模組

### 步驟 1：初始化 `osm_mapd` 獨立倉庫

```bash
cd osm_mapd
git init -b main
git add .
git commit -m "feat: osm_mapd for CandyPilot (by Candy)"
git remote add origin https://github.com/Candy0707/osm_mapd.git
git push -u origin main
```

### 步驟 2：在 CandyPilot 中掛載子模組

```bash
cd /path/to/openpilot
git submodule add https://github.com/Candy0707/osm_mapd.git sunnypilot/osm_mapd
git submodule update --init --recursive
```

> **注意**：`tw_roads.bin.gz` 與 `tw_roads_ground.bin.gz` 不內建於 Git 倉庫，車機連網時會由 `internal/updater` 自動從 GitHub Releases（`maps-latest`）下載並驗證 SHA256。

---

## 2. Cap'n Proto（`cereal`）欄位對接指南

### 2.1 訂閱來源：`struct GpsLocationIns`

`osm_mapd_launcher.py` 會將以下 `GpsLocationIns` 欄位轉送給 Go 引擎，其中 `altitude`、`verticalAccuracy`、`deltaAlt15s`、`roadGradePct`、`pitchDeg`、`gpsDropoutSec` 與 `positionError` 直接參與高架／平面單幀即時判別：

```capnp
struct GpsLocationIns {
  hasFix @0 :Bool;
  gpsOK @1 :Bool;
  fused @2 :Bool;
  latitude @3 :Float64;
  longitude @4 :Float64;
  altitude @5 :Float64;
  speed @6 :Float32;
  bearingDeg @7 :Float32;
  pitchDeg @8 :Float32;
  horizontalAccuracy @9 :Float32;
  verticalAccuracy @10 :Float32;
  bearingAccuracyDeg @11 :Float32;
  deltaAlt15s @12 :Float32;
  roadGradePct @13 :Float32;
  gpsDropoutSec @14 :Float32;
  gpsLatencySec @15 :Float32;
  wheelSpeedScale @16 :Float32;
  wheelSpeedOffset @17 :Float32;
  positionError @18 :Float32;
}
```

### 2.2 發佈輸出：`struct LiveMapDataSP`

`osm_mapd_launcher.py` 透過 `assign_if_exists` 寫入 `cereal/custom.capnp` 的巢狀 `LiveMapDataSP` 欄位：

- 頂層欄位：`speedLimitValid @0`、`speedLimit @1`、`speedLimitAheadValid @2`、`speedLimitAhead @3`、`speedLimitAheadDistance @4`、`roadName @5`、`ref @6`
- 子結構：`trafficLightAhead @8`、`stopSignAhead @9`、`speedCameraAhead @10`（`type` 為 `Text`）、`trafficIncidentAhead @11`（移除 `trafficLiveSpeedMps`）、`curvature @12`（`curvature`、`desiredCurvature`、`desiredsCurvature :Log.XYZTData`，已移除彎道減速判斷）、`cmsAhead @13`（獨立 CMS 看板）、`vdAhead @14`（獨立 VD 車流，全系統統一讀 `vdAhead.speedMps`）

確認 `cereal/services.py` 中已註冊 `"gpsLocationIns"` 與 `"liveMapDataSP"`。

---

## 3. 在 CandyPilot `manager` 中註冊啟動流程

在 `system/manager/process_config.py` 加入 `osm_mapd` 啟動項目（透過根目錄 `osm_mapd_launcher.py` 自動核對 SHA256 下載並啟動 Go ARM64 執行檔）：

```python
# 於 system/manager/process_config.py 中加入：
PythonProcess(
  "osm_mapd",
  "sunnypilot.osm_mapd.osm_mapd_launcher",
  always_run,  # 建議 always_run，讓車機停車連 Wi-Fi 時可透過幀調度更新圖資與測速點
),
```

---

## 4. `Params` 設定鍵一覽

| Param Key | 類型 | 預設值 | 說明 |
| :--- | :--- | :--- | :--- |
| `OsmMapdEnabled` | Bool (`"1"`/`"0"`) | `"1"` | 啟用 / 停用 `osm_mapd` |
| `OsmMapdRegion` | String | `"auto"` | 區域代碼（如 `"asia/taiwan"`），`"auto"` 會依首次 GPS 自動決定 |
| `OsmMapdGithubRepo` | String | `"Candy0707/osm_mapd"` | GitHub Releases 來源倉庫 |
| `OsmMapdLiveTrafficEnabled` | Bool (`"1"`/`"0"`) | `"1"` | 啟用 / 停用車機端免費公開即時路況輪詢 |
| `OsmMapdGpsService` | String | `"gpsLocationIns"` | 訂閱的 GPS 服務名稱（預設 `gpsLocationIns`） |
| `OsmMapdLastStatus` | JSON String（唯讀） | `{}` | 寫出目前版本、區域、圖資模式（`twrd`/`tiles`）、路名、速限、路況件數與 DTM 相對高度觀測值 |

---

## 5. 與 CandyPilot 縱向控制模組對接範例

```python
sm.update(0)
if sm.updated['liveMapDataSP']:
  map_data = sm['liveMapDataSP']
  # 基本資訊
  road_name = map_data.roadName
  speed_limit = map_data.speedLimit if map_data.speedLimitValid else 0.0
  next_limit = map_data.speedLimitAhead if map_data.speedLimitAheadValid else 0.0
  next_limit_dist = map_data.speedLimitAheadDistance

  # 紅綠燈與停止牌
  has_tl = map_data.trafficLightAhead.valid and map_data.trafficLightAhead.distance < 120.0
  has_stop = map_data.stopSignAhead.valid and map_data.stopSignAhead.distance < 100.0

  # 測速照相預警
  has_cam = map_data.speedCameraAhead.valid and map_data.speedCameraAhead.distance < 400.0
  cam_limit = map_data.speedCameraAhead.speedCameraAheadSpeedLimit
```

---

## 6. 首次上機檢查清單

1. 確認 GitHub Actions 的 `build-osm-maps.yml`（台灣含 `tw_roads.bin.gz` 與 `tw_roads_ground.bin.gz`）、`build-speed-cameras.yml` 與 `build-release-binary.yml` 皆至少成功執行過一次並產生 Release。
2. 確認 `cereal` 已重新編譯且 `gpsLocationIns` / `liveMapDataSP` 欄位生效。
3. 在車機 SSH 執行 `./bin/osm_mapd-linux-arm64 --check-config --data-dir /data/media/0/osm_mapd` 驗證設定與目錄權限。
4. 檢視 `OsmMapdLastStatus` 確認 `"source": "twrd"`、`"road_name"` 與 `"height_above_ground"` 正常更新。

---

*Signed by Candy*
