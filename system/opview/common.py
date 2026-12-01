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


# ===== 實驗模式（GET / POST /api/experimental_mode）=====
# 條件比照 openpilot 設定頁（selfdrive/ui/layouts/settings/toggles.py）：
#   - 需要 openpilot 縱向控制（alphaLongitudinalAvailable → AlphaLongitudinalEnabled，否則 CarParams.openpilotLongitudinalControl）
#   - 需要 ExperimentalModeConfirmed（設定頁的實驗模式說明確認；這裡不代替使用者確認）
#   - 關閉一律允許
# GET  → {"experimental_mode", "available", "confirmed", "reason"}；available=false 時 reason 是不能開的原因，
#        opview 依此把按鈕變灰、按下只顯示 reason 不送 POST
# POST → 不能開（縱向不可用 / 尚未取得車輛資訊）回 403；只有「尚未確認實驗模式說明」回 409
# selfdrived 的 params_thread 每 0.1 秒重讀 ExperimentalMode，寫入後即生效。
EXP_REASON_NO_CP = "尚未取得車輛資訊，請先發動一次再開啟實驗模式"
EXP_REASON_NO_LONG = "此車未使用 openpilot 縱向控制，無法開啟實驗模式"
EXP_REASON_NOT_CONFIRMED = "請先在 comma 設定頁開啟一次實驗模式並確認說明"


def _car_params_struct():
  # dragonpilot 系：cereal.car；sunnypilot / upstream 新版：opendbc.car.structs.car（同一個 capnp 結構）
  try:
    from cereal import car
  except ImportError:
    from opendbc.car.structs import car
  return car.CarParams


def experimental_long_available(params) -> bool | None:
  """openpilot 縱向控制是否可用；還沒有 CarParamsPersistent（從未發動）時回傳 None。"""
  try:
    cp_bytes = params.get("CarParamsPersistent")
  except Exception:
    cp_bytes = None
  if not cp_bytes:
    return None
  with _car_params_struct().from_bytes(cp_bytes) as cp:
    if cp.alphaLongitudinalAvailable:
      return bool(params.get_bool("AlphaLongitudinalEnabled"))
    return bool(cp.openpilotLongitudinalControl)


def experimental_unavailable_reason(long_available: bool | None) -> str:
  """不能開實驗模式的原因；可以開時回傳空字串。"""
  if long_available is None:
    return EXP_REASON_NO_CP
  if not long_available:
    return EXP_REASON_NO_LONG
  return ""


def experimental_mode_status(params, long_available: bool | None) -> dict:
  return {
    "experimental_mode": params.get_bool("ExperimentalMode"),
    "available": bool(long_available),
    "confirmed": params.get_bool("ExperimentalModeConfirmed"),
    "reason": experimental_unavailable_reason(long_available),
  }


def handle_experimental_mode(params, payload: Any, long_available: bool | None) -> tuple[int, dict]:
  """POST：回傳 (HTTP 狀態, JSON)。200 時帶寫入後的實際值。"""
  if not isinstance(payload, dict) or not isinstance(payload.get("enabled"), bool):
    return 400, {"error": 'body 需為 {"enabled": true | false}'}
  enabled = payload["enabled"]
  if enabled:
    reason = experimental_unavailable_reason(long_available)
    if reason:
      return 403, {"error": reason}  # 不能開：403；409 只留給「尚未確認實驗模式說明」
    if not params.get_bool("ExperimentalModeConfirmed"):
      return 409, {"error": EXP_REASON_NOT_CONFIRMED}
  params.put_bool("ExperimentalMode", enabled)
  return 200, {"experimental_mode": params.get_bool("ExperimentalMode")}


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
  params.put_bool("OpviewAutoHoldPaused", paused)
  return 200, auto_hold_status(params)
