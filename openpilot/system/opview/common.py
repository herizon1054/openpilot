"""opview 共用模組（設定 / :5088 端點邏輯）：dplcc、dp0111pre、Candy0707 test 共用「同一份」檔案。

  dragonpilot 系：system/opview/common.py      sunnypilot 系：openpilot/system/opview/common.py
  匯入路徑一律 openpilot.system.opview.common。

放的是不依賴 HTTP 框架的邏輯，給：
  - manager 的 process_config（opview 開關）
  - webrtcd（區網存取要看 opview 開關）
  - :5088 服務：dp 的 dashy serverd（aiohttp）、sp 的 opviewd（ThreadingHTTPServer）
各分支只負責把 HTTP 請求交給這裡、把 (狀態碼, JSON) 回給手機。

**不要在各分支各自修改這個檔案**：要改就改 opview repo 的 docs/comma_reference/shared/，再複製到每個分支。
"""
from typing import Any

# ===== opview 開關 =====
# 各系列原本的開關參數都保留（設定畫面不用改）：
#   sunnypilot 系：OpviewEnabled（開發人員設定「Enable opview」、sunnylink）
#   dragonpilot 系：dp_dev_opview（dragonpilot/settings/min-feat.dev.opview.*）
# 程式一律呼叫 opview_enabled()，任一個存在且為 True 就算開啟；分支沒有的參數直接略過（不丟例外）。
OPVIEW_ENABLE_PARAMS = ("OpviewEnabled", "dp_dev_opview")


def opview_enabled(params) -> bool:
  for key in OPVIEW_ENABLE_PARAMS:
    try:
      if params.get_bool(key):
        return True
    except Exception:
      continue  # 這個分支沒有這個參數（UnknownKeyName）
  return False


# ===== 實驗模式（/api/experimental_mode）：2026-12-10 移除 =====
# opview 拿掉實驗模式切換按鈕（新版 openpilot 已移除實驗模式開關），
# 這裡的實驗模式狀態 / 切換函式與 :5088 端點一併移除。分支若還留著舊端點也無妨（opview 不再呼叫）。


# ===== Auto Hold 按鈕（GET / POST /api/auto_hold）=====
# 寫入 OpviewAutoHoldPaused（每次發動重置為「恢復」），card 的 params_thread 每 0.1 秒讀取並交給 carcontroller：
#   暫停 → 不允許保持，狀態機回到 IDLE，保持中立即放開；恢復 → 重新計時 2 秒才保持。
#   暫停中車速超過 30 km/h 時 card 會自動清除暫停旗標（自動恢復）。
# 實際狀態由 card 寫入 OpviewAutoHoldState（bit0 可用、bit1 已暫停、bit2 保持中），webrtcd 附在 carState 送給 opview；
# opview 的按鈕顏色以 webrtcd 回報為準，不以這裡的 HTTP 回應為準。
# 恢復一律允許；暫停只在 comma 回報「可用」時允許（自動煞車維持開啟、車輛符合條件、已發動）。
AUTO_HOLD_NOT_AVAILABLE = "comma 端自動煞車維持未啟用（需開啟設定並發動車輛）"


def auto_hold_status(params) -> dict:
  try:
    state = int(params.get("OpviewAutoHoldState") or 0)
  except Exception:
    state = 0
  try:
    paused = bool(params.get_bool("OpviewAutoHoldPaused"))
  except Exception:
    paused = False
  return {"paused": paused, "available": bool(state & 1), "holding": bool(state & 4)}


def handle_auto_hold(params, payload: Any) -> tuple[int, dict]:
  """POST：回傳 (HTTP 狀態, JSON)。200 時帶寫入後的狀態。"""
  if not isinstance(payload, dict) or not isinstance(payload.get("paused"), bool):
    return 400, {"error": 'body 需為 {"paused": true | false}'}
  paused = payload["paused"]
  if paused and not auto_hold_status(params)["available"]:
    return 409, {"error": AUTO_HOLD_NOT_AVAILABLE}
  params.put_bool("OpviewAutoHoldPaused", paused, block=True)
  return 200, auto_hold_status(params)


# ===== opview 動態實驗模式指令（/api/opview/exp_command）：2026-12-29 移除 =====
# E2E 改由 comma 端自己判斷（osm_mapd，dragonpilot/selfdrive/controls/lib/lon_osm_e2e.py），手機不再控制 E2E。
# 舊版 opview 還會送：端點不存在 → 404，App 顯示「分支不支援」，沒有其他影響。
