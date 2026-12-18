# dragonpilot → openpilot v1.0（dpap 分支）移植報告

- 目標分支：`herizon1054/openpilot` `dpap`（commit `3b38c12`，2026-12-18，commaai openpilot v1.0、子模組已攤平）
- dragonpilot 來源：附件 `dev-alpha.zip`（dragonpilot dev/alpha，上游基底 commaai `0446406`，2026-08-16）
- 方法：以 commaai `0446406`（含子模組各自 pin 的 commit）為共同祖先，對每個 dragonpilot 改動做三方合併到 dpap；衝突與「乾淨合併但上游 API 已改」的檔案逐一人工處理。
- 附件 `dev-devel-staging.zip`（commaai devel-staging 2026-06）比 dev-alpha 的基底還舊，只作參考，未用作合併基底。

---

## 1. 裝置支援

| 裝置 | 識別 | panda | pandad | 安全碼 (safety) | 備註 |
|---|---|---|---|---|---|
| C3（comma three，TRES） | devicetree `tici`，panda MCU H7 | 上游 v1.0 `panda/`（tres） | 上游 `openpilot/selfdrive/pandad` | **v1.0 新 safety + ALKA 移植** | `10_tici_hw.sh` 匯出 `TICI_TRES=1` |
| C3（comma three，DOS） | devicetree `tici`，panda MCU F4 | `panda_tici/`（F4 韌體） | `dragonpilot/selfdrive/pandad_tici`（USB，支援 aux panda） | **舊版 safety（dev-alpha，含 ALKA）**，見 §3 | `TICI_DOS=1`，自動掛 NVMe |
| C3X | `tizi` | 上游 v1.0 | 上游 | v1.0 新 safety + ALKA | |
| C4（comma four） | `mici` | 上游 v1.0（cuatro） | 上游 | v1.0 新 safety + ALKA | mici UI 已移植 ALKA 顯示、dashy QR 頁 |
| C3L / C3XL（Lite，無 modem/喇叭/DM 鏡頭） | `tici` + I²C 0x10 無回應 → `LITE=1` | 依上列 TRES/DOS | 同上 | 同上 | 關閉 micd/soundd/dmonitoring，改用 `beepd`；免註冊；amplifier 關閉 |

C3 專屬項目全部保留：`hardware.h` 補回 `tici` 型號（未知型號不再 assert 崩潰）、AR0231 鏡頭驅動、`agnos.py` 的 tici abl/boot 分割區保留（`dragonpilot/system/hardware/agnos_tici.json`）、tici IRQ affinity、tici 20 FPS、音量曲線、光感補償。

## 2. ALKA 移植（重點）

### 2.1 上游 v1.0 safety 架構變動
v1.0 把所有 safety 全域變數收進 `SafetyState safety`（每幀狀態）與 `SafetySetup safety_setup`（模式設定），並以 `safety_a / safety_b` **雙份冗餘**執行每個 hook、比對結果；`tests/test_globals.py` 會檢查編譯後不得出現其他可寫全域變數。dragonpilot 原本的 `alka_allowed`、`lkas_on`、各品牌旗標都是全域變數，無法直接合併，因此是**依新架構重寫**而非套 patch。

### 2.2 核心
| 項目 | 新位置 |
|---|---|
| `ALT_EXP_ALKA = 1024` | `declarations.h`（與 Python `ALTERNATIVE_EXPERIENCE.ALKA = 1024` 一致） |
| `lkas_on` | `SafetyState`（跟著冗餘比對） |
| `alka_allowed` 與品牌旗標 `toyota_unsupported_dsu / toyota_lock_ctrl / hyundai_escc / honda_nidec_stock_long / subaru_impreza_2018` | `SafetySetup` |
| `lat_control_allowed()` | `lateral.h`：`controls_allowed` 或（`alka_allowed` 且 `ALT_EXP_ALKA` 且 `lkas_on` 且 `vehicle_moving`）；lateral.h 內所有 `controls_allowed` 判斷改用它 |
| `rx_ext` / `tx_ext` hook | `safety_hooks` 新欄位；`safety.h` 的 rx/tx/fwd 流程加入（rx_ext 收所有有效訊息；tx_ext 擴充白名單並參與 relay 故障偵測與轉發封鎖） |
| 旗標重置 | `set_hooks_copy()` 在呼叫 mode init 前把上述 dp 欄位清為 false（`safety_setup` 不會被整體重置，不清會殘留到下一個模式） |

### 2.3 各品牌
| 品牌 | ALKA 主開關來源 | 其他 dp 功能 |
|---|---|---|
| Toyota | `rx_ext`：PCM_CRUISE_2 0x1D3 bit15；DSU 車款 DSU_CRUISE 0x365 bit0 | unsupported DSU、lock_ctrl（0x750 UDS） |
| Hyundai CAN | `rx_ext`：SCC11 0x420 bit0（非 openpilot 縱向時） | **ESCC**：放行 SCC12 的 AEB 欄位、ESCC 專用 TX 表 |
| Hyundai CAN-FD | SCC_CONTROL bit66 | |
| Honda Nidec / Bosch | ACC main（0x326 / 0x1A6） | Nidec stock long（只送方向盤）；0xE4/0x194 改用 `lat_control_allowed()` |
| Ford | EngBrakeData CcStat 3/4/5 | |
| Mazda | CRZ_CTRL bit17 | |
| Nissan | Leaf 0x239 bit17；X-Trail/Altima 0x1B6 bit36 | |
| Subaru / Subaru 舊平台 | Cruise_On bit40 / bit48 | Impreza 2018 扭力 3071 |
| VW MQB | `volkswagen_common.h` ACC 狀態 | |
| VW PQ | Motor_5 bit50（**縱向/非縱向都追蹤**，主開關關閉即退出控制，與 dp 相同） | |

### 2.4 openpilot 端
`card.py` 依 `dp_lat_alka` 設 `alternativeExperience |= ALKA` 並發布 `carStateExt.lkasOn`；`controlsd.py` 以 `Alka` 類別重算 `latActive`（需校正完成、檔位、安全帶、車門、最低速）；`selfdrived` 在 ALKA 時仍顯示 WARNING 類警示；`soundd` 的 ALKA 開關提示音；UI（大 UI 與 mici）在未啟用但 ALKA 作用時顯示藍色路徑、方向盤不淡出。

## 3. 刻意的差異（與 dp dev-alpha 或上游不同之處）

1. **C3-DOS 的 panda 韌體使用舊版 safety。** v1.0 的新 safety（雙份冗餘＋MPU 隔離）無法放進 `panda_tici` 這套舊 F4 韌體。因此把 dev-alpha 的 `opendbc/safety`（含 ALKA）原樣放到 `panda_tici/legacy_opendbc/`，`panda_tici` 韌體、它的 libpanda 測試庫與 `pandad_tici` 主機端都改為對這份編譯。Python 端 safety 旗標比對結果：所有品牌數值一致，唯一差異是 Tesla bit 2（舊=FSD_14，新=已棄用、Python 不會再設）。
2. **縱向規劃器**：v1.0 已移除實驗模式切換，e2e 永遠參與 blend。dp AEM 啟用時仍可退回「只 ACC」（拿掉 e2e 候選）；APM、ACM、accel-eq、accel logger 保留。accel-eq 的「Stock」曲線改成鏡像 v1.0 行為（各速度 `ACCEL_MAX`），未選自訂 profile 時與上游完全相同。
3. **ExperimentalMode 參數已不存在**：從 dp 設定與 dashy 白名單移除；dashy Tesla 主題點擊切換會失敗但不影響其他功能。
4. **Hyundai `HyundaiFlags.ESCC` 改為 `2**28`、`ESCC_LEAD` 改為 `2**29`**（上游把 `2**27` 給了 `HAS_BSM`）。Toyota `SDSU = 2**15` 與上游 `HAS_BSM = 2` 並存。
5. **Honda EPS mod**：v1.0 Honda 轉向改為線性 `STEER_MAX`，原本的 `torqueBP/V` 已刪。改為新增 `HondaFlags.EPS_MODIFIED`，只有改過 EPS 的 Civic / CR-V 5G 才在 `CarControllerParams` 啟用非線性查表（與 dp 原曲線相同）。
6. **SCC12 checksum**：v1.0 packer 會自己算 `CR_VSM_ChkSum`，ESCC 只負責把雷達 AEB 狀態填入，手算 checksum 已移除。
7. **pandad.py**：沿用 v1.0 新流程，但 panda 開機等待由 1 秒改為 15 秒（dp 針對 o3XL 開機約 9.6 秒、避免每次開機都被誤判成要重燒韌體）。
8. **soundd**：v1.0 佔用了 -1/-2 作為 CRITICAL_MAX 音效 key，dp 的 ALKA 提示音改為 -101/-102。
9. **mici 主畫面**：v1.0 的 alerts 已不在捲動列，dashy QR 頁放在 home 左邊，開機時自動捲到 home。
10. **updated.py**：dp 的更新頻道過濾會把自訂分支名（如 `dpap`）濾掉並在 `self.branches[...]` KeyError；已改為一律保留「目前分支」與「目標分支」。
11. **pandad_tici**：改用 v1.0 msgq API（無 `Context`），`LOGT`→`LOGD`，health 結構改引用 `panda_tici/board/health.h`。
12. **AR0231**：v1.0 刪除 `SensorInfo::registers_offset / stats_offset`（本來就沒被讀取），移除 ar0231.cc 中這兩行指派。
13. **SConstruct**：產生器改用 `python generate_*.py` 執行，不依賴檔案的可執行權限（Windows 覆蓋後權限會遺失）。
14. 上游已移除、因而一併放棄的 dp 項目：`modem` 行程、`bridge` 行程、大 UI 的實驗模式按鈕、`V_CRUISE_INITIAL_EXPERIMENTAL_MODE`、`DISABLE_STOCK_AEB`。
15. 保留 dp 的行為：未註冊裝置可開機（不鎖 registered_device）、`DisableLogging` 改為 PERSISTENT、行車中不開 livestream（opview 例外）、uploader/athena 可依 `dp_dev_disable_connect` 關閉。

## 4. 驗證結果（在 x86 PC 上進行）

| 項目 | 結果 |
|---|---|
| opendbc safety 全套測試（含 ALKA 全品牌、tx_ext、ESCC、Honda stock long、test_globals 冗餘檢查） | 3785 passed |
| opendbc 車輛測試（interfaces / platform configs / fw fingerprint / Hyundai 含 ESCC / Honda / Toyota） | 全過 |
| 上游 panda H7 韌體（含移植後 ALKA safety）arm-none-eabi 編譯，DEBUG 與 RELEASE（無 ALLOW_DEBUG） | 成功、`-Werror` |
| panda_tici F4/H7 韌體＋libpanda（legacy safety） | 成功；can.h hash 與 pin 值一致 |
| 整個 openpilot `scons`（含 pandad_tici、extras：replay / jotpluggler / 測試庫） | 成功 |
| camerad（AR0231 / camera_qcom2）以 AGNOS kernel 標頭語法檢查 | 通過（spectra.cc 的錯誤來自標頭版本，與 dp 改動無關） |
| controls（含 test_alka）、longitudinal maneuvers、selfdrived、car、manager、UI 單元測試、dragonpilot 全部測試 | 全過，僅 1 個 accel-eq 測試在此檔案系統上因 mtime 精度失敗（兩次寫入落在同一時間戳，與移植無關） |
| capnp schema（`modelExt @109` 等 dp 自訂事件） | 載入正常 |

## 5. 未能在此驗證、上車前請注意

1. **UI 沒有實際開窗執行**（雲端環境 raylib 無法建立 GL 視窗）。所有 UI 模組都能 import，但大 UI（C3/C3X）與 mici（C4）的畫面請上車目視確認：ALKA 藍色路徑、torque bar、dashy QR、dp 設定頁。
2. **C3-DOS 為舊 safety＋新 openpilot 的組合**：旗標數值已比對一致，但 v1.0 若有車款改了送出的訊息格式／限制，舊韌體可能拒送（會出現 controls mismatch 類錯誤）。DOS 車主請先在停車場測試。
3. camerad 只能在裝置上完整編譯；AR0231（C3）請確認道路鏡頭有畫面。
4. 需要裝置上的 AGNOS 版本符合 v1.0 要求；C3 依賴 `agnos_tici.json` 保留 abl/boot。
5. Nissan X-Trail/Altima 的 0x1B6 不在 rx 白名單，ALKA 狀態可能永遠不會更新（dp 原本就是這樣，未更動）。
6. dashy 前端的 accel-eq「Stock」預設顯示仍是舊曲線（1.6→0.6），實際生效的是 v1.0 的 `ACCEL_MAX`；只影響顯示。

## 6. 覆蓋與建置

1. 解壓後把資料夾內容**整個覆蓋**到 `dpap` 分支的工作目錄（新增約 184 個檔案、修改約 122 個）。
2. Windows 覆蓋會遺失可執行位元；若用 Windows 的 git 提交，建議補上：
   ```
   git update-index --chmod=+x generate_settings.py generate_dp_params.py generate_settings.sh dragonpilot/dashy/dashyd.py dragonpilot/dashy/serverd.py dragonpilot/selfdrive/ui/update_translations.py dragonpilot/system/manager/vehicle_model_collector.py
   ```
   （SConstruct 已改為不依賴這些權限，這一步只是保險。）
3. `opendbc/car/dp_params.py`、`params_keys.h` 等產生區塊已預先產生；裝置 `scons` 時會自動再產生一次（冪等）。
4. big model `.pkl` 仍是 LFS pointer，沿用 dpap 原本的下載機制。

## 7. 主要檔案

- safety：`opendbc_repo/opendbc/safety/{declarations.h,safety.h,lateral.h,__init__.py}`、`modes/{toyota,hyundai,hyundai_common,hyundai_canfd,honda,ford,mazda,nissan,subaru,subaru_preglobal,volkswagen_common,volkswagen_mqb,volkswagen_pq}.h`、`tests/{test_alka,test_tx_ext,test_honda_nidec_stock_long,test_hyundai,common}.py`、`tests/libsafety/safety.c`
- C3-DOS：`panda_tici/legacy_opendbc/`、`panda_tici/SConscript`、`panda_tici/tests/libpanda/SConscript`、`dragonpilot/selfdrive/pandad_tici/{SConscript,panda.h,pandad.cc}`
- 車輛：`opendbc/car/{toyota,hyundai,honda,subaru}/values.py`、`honda/{interface,carcontroller}.py`、`hyundai/{carstate,hyundaican,radar_interface}.py`、`fw_versions.py`、`radar_interface.py`
- openpilot：`selfdrive/controls/lib/longitudinal_planner.py`、`selfdrive/pandad/pandad.py`、`system/manager/process_config.py`、`system/hardware/hardwared.py`、`system/updated/updated.py`、`selfdrive/ui/{soundd,ui_state}.py`、`selfdrive/ui/{onroad,mici/onroad}/*_renderer.py`、`mici/onroad/torque_bar.py`、`mici/layouts/main.py`、`layouts/sidebar.py`、`system/ui/{lib/application.py,widgets/list_view.py}`、`system/camerad/sensors/ar0231.cc`、`SConstruct`
- dp 整包：`dragonpilot/`、`panda_tici/`、`generate_settings.py`、`generate_dp_params.py`、`ALKA_DESIGN.md` 等
