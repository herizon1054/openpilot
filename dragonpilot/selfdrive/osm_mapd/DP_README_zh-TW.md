# 動態 E2E（OSM）：dp1.0_crazy 版說明

原始程式：[Candy0707/osm_mapd](https://github.com/Candy0707/osm_mapd) `8462164`，整個資料夾實體帶入（不是 submodule / 連結）。
GPS 慣導融合 `dragonpilot/selfdrive/gpsd/gps_ins_fuser.py` 來自 Candy0707/openpilot `Candy-OSM`。

## 資料流

```
comma GPS + 慣導 → gps_ins_fuser → gpsLocationIns → osm_mapd（Go）→ liveMapDataSP
  → plannerd：lon_osm_e2e.py 判斷 → LBM 當幀改純 e2e（longitudinalPlanExt.osmE2e 有記錄）
```

不需要手機。要開「縱向混合模式 (LBM)」才有作用；沒開 LBM 時 v1.0 本來就一直把 e2e 當候選。

## 和 Candy 版不同的地方（刻意）

| 項目 | 說明 |
|---|---|
| 執行檔 | 放在 `prebuilt/`，不會自動換成 Candy 的新版；只有圖資會更新 |
| 圖資 | 台灣用 `opview-osm` 最新 Release；中國用 `cn-roads` 的省份檔。Go 端新增 .opj 讀取（`internal/twrd/pack.go`） |
| E2E 目標 | 新增 `e2eAhead`：前方號誌／平交道／路口清單、是否分不出高架平面、測速點（`internal/matcher/e2e_ahead.go`） |
| 測速點方向 | 約 47% 沒標方向。Candy 只綁最近的一條車道；這裡同一條路的對向車道也算（`camWays`） |
| 重疊道路 | 分不出高架或平面時：70 km/h 以上不切，以下用最近的號誌；測速照相一律不判斷 |
| 彎道 | 新增急彎點（`internal/matcher/e2e_curve.go`）。預估側向加速度超過 0.35 g 才切，規則同 opview；可和 DTSC 一起開 |
| 延遲補償 | opview 的提前距離有另外加延遲時間，這裡全部拿掉；號誌、平交道、路口連公式裡的 1 秒反應時間也拿掉 |
| 即時路況 | 預設關閉 |

## 設定

「縱向混合模式 (LBM)」開關旁邊的藍色「OSM/E2E設定」按鈕，點下去跳到設定頁（裝置和 dashy 都有）：

- 動態 E2E（OSM）、E2E 切換距離、沒標號誌的路口也切、彎道切換 E2E、測速照相切換 E2E（只有繁體中文）
- 圖資：檢查更新、各地區下載／刪除、刪除全部。繁體只有台灣，簡體只有中國各省，其他語言兩邊都有
- 檔案位置：`/data/media/0/osm/offline`。每 24 小時自動檢查一次，也可以手動檢查；停車時才更新

程式位置：

| 檔案 | 內容 |
|---|---|
| `dragonpilot/settings/min-feat.lon.osm-e2e.py` | 設定項目，分類是 `"OSM/E2E"`，有自己的頁面 |
| `dragonpilot/selfdrive/ui/layouts/settings/osm_panel.py` | 裝置的 OSM/E2E 頁與按鈕（沿用 DP 頁的畫法） |
| `dragonpilot/dashy/web/dist/js/osm_panel.js` | dashy 的 OSM/E2E 按鈕與圖資清單，手寫附加檔。dashy-web 重新部署 `dist` 時要保留這個檔和 `index.html` 載入它的那一行 |
| `dragonpilot/selfdrive/osm_mapd/panel.py` | 兩邊共用的圖資狀態文字與動作 |

## 重新編譯執行檔

需要 Go 1.22 以上。改過 `cmd/`、`internal/` 後一定要重編，comma 執行的是 `prebuilt/osm_mapd-linux-arm64`：

```
cd dragonpilot/selfdrive/osm_mapd
go vet ./... && go test ./...
bash prebuilt/build.sh arm64
```
