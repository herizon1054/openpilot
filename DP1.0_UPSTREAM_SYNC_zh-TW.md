# dp1.0_crazy ← dragonpilot/dev `1.0/*` 同步紀錄

這份檔案記錄 dp1.0_crazy 追蹤 dragonpilot/dev（https://github.com/dragonpilot/dev）所有 `1.0/` 開頭分支的進度。
每日追蹤時，以下方「已比對的分支 head」為基準，只看之後的新 commit。

## 判斷原則

- **移植**：官方修正的問題 crazy 也有，而且能乾淨套用（bug 修正、v1.0 API 改名的適配）。
- **只回報、不自動推**：新功能（crazy 沒有的功能）、會改變行為但官方標註「未實車」的大改動、碰到 safety（opendbc/safety、panda 韌體）的改動、和 crazy 自有修改衝突的改動。
- **永久排除（Merlin 指定，不移植、不回報）**：`min-feat/lon/accel-eq`（加速等化）、AEM（任何 aem 相關分支或 commit）、`min-feat/dev/go-alert`（前車起步提示）。官方之後就算有更新也一律跳過，只更新 sync-heads 的 head。
- **略過**：crazy 已經有、或 crazy 用不同做法刻意分歧的項目（例如 C3 DOS 用 legacy safety、dashy 舊版架構、`lat_*`/`lon_*` 檔名）。
- 官方的分支結構：`1.0/core` → `core-feat/hooks` → `core-feat/panel` → `core-feat/hooks-safety`；每個 `min-feat/*` 是 hooks-safety＋單一功能；`1.0/content` 是全部 min-feat 的合併版；`brand/*` 疊在 content 上。比對功能時，用「分支自己的 commit」或「相對 hooks-safety 的差異」，不要用相對 v1.0 的整包差異。

## 同步紀錄

### 2026-12-21（第一次全面比對）

已移植並推送：
- `pandad_tici`：IsOnroad 參數已不存在 → 改用 `deviceState.started`（官方 c3 分支）
- C3 LTE modem 程式 `modem_tici`（官方 c3 分支 e85c658）
- dashy：拒絕跨站 POST、請求大小上限、SSE 寫入逾時（官方 dashy 分支 7a3d1ae）
- beepd：`AudibleAlert.warningImmediate` 在 v1.0 拆成 System/User，舊寫法會讓 beepd 第一次警示就崩潰（官方 o3 c76d6a1）
- auto-shutdown：計時器改成受 ignition／in_car／DisablePowerDown 保護的關機條件，0 分鐘不再被當成關閉，設定改了不用重開機（官方 f40d669）
- model-selector：選到 openpilot 已不認得的車型名稱時忽略，避免 card KeyError 卡在「Waiting to start」（官方 531a157）
- ACM：開關從 2025-11 重寫後就一直沒作用（`enabled` 永遠 False），改成限制巡航減速為車輛自然滑行減速（官方 a018d81，官方註明 1.0 未實車）

只回報、未移植（crazy 沒有的新功能）：
（accel-eq、go-alert 已依 Merlin 指示永久排除）

Merlin 指示追加移植（12-21 16:46）：
- `brand/toyota/ars510`：雷達 ACC 的 Toyota（RAV4 2022+、C-HR TSS2、Yaris）從 ARS510 的 ACC 目標取得雷達前車（b1f2a85＋ae3e26b）。opendbc Toyota 測試 30 個全過（含 ars510 的 10 個）。之後這個分支的更新照一般規則追蹤：修正自動移植，大改動回報。

crazy 自有調整（和官方刻意分歧）：
- 官方 ACM（`1.0/min-feat/lon/acm`，Rick Lan）2026-12-26 依 Merlin 指示移除，改用 Candy0707 Candy-OSM 的 ACM，併入加速個性化（`lon_accel_personality.py`，單一開關 `dp_lon_accel_personality_enabled`）。之後同步請略過官方 lon/acm。
- ARS510 的車（RADAR_ACC：C-HR TSS2、RAV4 2022/2023、Yaris）不載入 radard_ext（雷達備援），改用原廠前車選擇。ARS510 每個週期只有一個點（自家 ACC 目標），radard_ext 的切入預測、靜止救援、多點大型車都沒有依據，門檻也只用 Corolla TSS2 驗證過（`radard.dp_use_radard_ext()`）。官方沒有 radard_ext，這是 crazy 自己的閘門。

確認 crazy 已正確、不需移植：
- ALKA 提示音 key 已在 -101/-102，不和 v1.0 的 CRITICAL_MAX/DM_CRITICAL_MAX 衝突
- border-indicator 已改用 `chestnut_*`
- ext-radar 已處理 RadarPoint 的 deprecated 欄位
- road-edge 的 modelExt valid 已在 selfdrived 處理
- chestnut 的 30_chestnut.sh 只有註解不同

### 2026-12-23

有更新的分支：只有 `min-feat/dev/opview`（3fa4814 → a7ae7c6）。

略過（crazy 已有或刻意分歧）：
- opview a7ae7c6「webrtcd: restore openpilot v1.0 raw bridge mode and startup teardown」：crazy 已有同樣修正（935b159），webrtcd.py 對應段落一致，`test_webrtcd_v1_compat.py` 內容相同。
- opview 2e29b14「align with opview upstream-PR reference」：官方為了 dp 1.0 拿掉 Auto Hold（opviewAutoHold、/api/auto_hold）、tdx 丟棄清單、livePose↔deviceMotion 別名與姿態精簡；這些在 crazy 都是現役功能（Toyota 自動煞車維持等），不移植。encoderd 只多一行 LOGW，無行為差異，不移植。

官方已刪除的分支（從 sync-heads 移除）：`min-feat/dev/c3`、`min-feat/dev/dashy`、`min-feat/dev/o3`、`min-feat/dev/on-off-road`、`min-feat/lat/alka`。crazy 已移植的內容不受影響。

### 2026-12-24

有更新的分支：只有 `min-feat/lat/lca`（d84997a → 66753dd）。

略過（crazy 已有）：
- lca 66753dd「LCA: 修正自動變道會連續變兩個車道」：crazy 已有同樣修正（0b3d7d1），`desire_helper.py` 的 `dp_lat_lca_auto_done` 設定、自動觸發條件與關燈後重置邏輯一致。

## 已比對的分支 head

<!-- sync-heads:begin -->
    1.0/brand/hkg/escc 4caa3bc1a3
    1.0/brand/hkg/smdps 2564461733
    1.0/brand/honda/eps-mod 8bb251dea6
    1.0/brand/honda/nidec-stock-long 9b5b73e10a
    1.0/brand/subaru/torque-3071 d094ae714f
    1.0/brand/toyota/ars510 ae3e26b7b0
    1.0/brand/toyota/door-auto-lock-unlock 25cf2d56b0
    1.0/brand/toyota/dsu-bypass 31a2b4288a
    1.0/brand/toyota/radar-filter 4979478241
    1.0/brand/toyota/safety-common 63bbb05acb
    1.0/brand/toyota/sdsu c5f614f71b
    1.0/brand/toyota/stock-lon 97dbb8fd08
    1.0/brand/toyota/tss1-sng 695cc3b5ba
    1.0/brand/toyota/zss 629254b5b9
    1.0/brand/vag/a0-sng ce7ad91902
    1.0/brand/vag/avoid-eps-lockout 90beb7777f
    1.0/brand/vag/pq-no-dashcam 18d734a4a2
    1.0/content 4ad87b5cf5
    1.0/core 4f2bc67049
    1.0/core-feat/hooks 183f301ceb
    1.0/core-feat/hooks-safety 24ba9c404e
    1.0/core-feat/panel 8583a5e5d9
    1.0/devel-staging 336ce39d52
    1.0/min-feat/dev/alert-mode d399e880c7
    1.0/min-feat/dev/auto-shutdown f40d66994d
    1.0/min-feat/dev/chestnut bb60256d3b
    1.0/min-feat/dev/delay-loggerd d3223a9c81
    1.0/min-feat/dev/disable-connect d7b39e66f3
    1.0/min-feat/dev/fan-controller 14a516fabc
    1.0/min-feat/dev/go-alert 2ec80f561a
    1.0/min-feat/dev/gpsd aaccbf3768
    1.0/min-feat/dev/model-selector 62096b1c3c
    1.0/min-feat/dev/opview a7ae7c6e89
    1.0/min-feat/dev/tether-on-boot 95f290db1b
    1.0/min-feat/lat/lca 66753ddb27
    1.0/min-feat/lat/road-edge-detection ff0001aa86
    1.0/min-feat/lon/accel-eq cd18c06688
    1.0/min-feat/lon/acm a018d816dc
    1.0/min-feat/lon/apm 01e48931e5
    1.0/min-feat/lon/ext-radar 70b26f9773
    1.0/min-feat/ui/border-indicator 6038665836
    1.0/min-feat/ui/display-mode 5031abb4c9
    1.0/min-feat/ui/hide-hud 3686e776b0
    1.0/min-feat/ui/lead-stats 33aab435a2
    1.0/min-feat/ui/rainbow-path a09d47f933
    1.0/min-feat/ui/torque-bar 6382a2202c
<!-- sync-heads:end -->
