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
import json
import os
import time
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
# opview 拿掉實驗模式切換按鈕（新版 openpilot 已移除實驗模式開關，E2E 改由「動態E2E模式-OSM判定」自動切換），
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



# ===== opview 動態實驗模式指令（POST /api/opview/exp_command，2026-12-08）=====
# 判斷全部在手機（opview）：手機 GPS＋OSM 道路資料比對在哪一條路、沿路找前方號誌、依車速算進入距離，
# 決定後約每 0.5 秒送指令（改變時立即送）：
#   {"seq": int, "mode": "blended" | "acc" | null, "ttl_ms": 指令有效時間（預設 1500，限 200～5000）,
#    "reason", "sig_m", "center_m", "kind", "road", "src", "jn_m"（後面這些只記錄，comma 不拿來判斷模式）}
#   2026-12-22 dp1.0_crazy 紅綠燈停等（traffic stop）第三階段：kind / sig_m / jn_m 拿來當「前方有路口」的先驗；
#   jn_m = 前方最近沒標號誌的路口距離（新欄位，手機端要另外加；舊版手機不送也沒關係）
# comma 只照做（有效時間內）：mode = "blended" → 實驗模式（E2E）；"acc" → ACC（MPC），兩者都蓋過實驗模式開關與 AEM；
#   mode = null（手機不確定在哪一條路）、過期（手機斷線 / 關閉功能 / 停止送）→ 不介入，照 comma 自己的設定。
# 這裡只驗證格式（parse_exp_command）。傳給規劃器的方式依分支：
#   sunnypilot 系（2026-12-09）：opviewd 發 cereal 訊息 opviewIntersection，plannerd 用 SubMaster 收（不寫檔、會進 rlog）
#   dragonpilot 系：handle_exp_command 記下 comma 收到的時間（time.monotonic），原子寫入 /dev/shm；規劃器用 ExpCommandReader 讀
EXP_CMD_FILE = "/dev/shm/opview_exp_cmd.json"
EXP_CMD_TTL_DEFAULT_S = 1.5
EXP_CMD_TTL_MIN_S = 0.2
EXP_CMD_TTL_MAX_S = 5.0
EXP_CMD_MODES = (None, "blended", "acc")


def parse_exp_command(payload: Any) -> tuple[int, dict]:
  """驗證 opview 的指令。回傳 (200, 指令內容) 或 (400, {"error": ...})。指令內容不含收到時間 t。
  2026-12-09：sunnypilot 系（opviewd）用這個結果發 cereal 訊息 opviewIntersection；dragonpilot 系照舊寫 /dev/shm（handle_exp_command）。"""
  if not isinstance(payload, dict):
    return 400, {"error": "body 需為 JSON 物件"}
  mode = payload.get("mode")
  if mode not in EXP_CMD_MODES:
    return 400, {"error": f"mode 需為 {EXP_CMD_MODES}"}
  ttl = payload.get("ttl_ms")
  if ttl is None:
    ttl_s = EXP_CMD_TTL_DEFAULT_S
  elif isinstance(ttl, (int, float)) and not isinstance(ttl, bool):
    ttl_s = min(max(float(ttl) / 1000.0, EXP_CMD_TTL_MIN_S), EXP_CMD_TTL_MAX_S)
  else:
    return 400, {"error": "ttl_ms 需為數字"}

  def num(key):
    v = payload.get(key)
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and -1e5 < v < 1e5 else None

  def text(key, n=64):
    v = payload.get(key)
    return v[:n] if isinstance(v, str) else None
  seq = payload.get("seq")
  return 200, {
    "mode": mode,
    "ttl_s": ttl_s,
    "seq": seq if isinstance(seq, int) and not isinstance(seq, bool) else None,
    "reason": text("reason", 16),
    "sig_m": num("sig_m"),
    "center_m": num("center_m"),
    "kind": text("kind", 16),
    "jn_m": num("jn_m"),
    "road": text("road"),
    "src": text("src", 8),
  }


def exp_command_mode(mode: Any, age_s: float, ttl_s: Any) -> str | None:
  """指令在有效時間內才算：'blended' / 'acc'；過期、格式不對、'none' → None（不介入）。age_s = 現在 − 收到時間。"""
  if mode not in ("blended", "acc"):
    return None
  ttl = float(ttl_s) if isinstance(ttl_s, (int, float)) and not isinstance(ttl_s, bool) and ttl_s > 0 else EXP_CMD_TTL_DEFAULT_S
  if age_s < -1.0 or age_s > min(ttl, EXP_CMD_TTL_MAX_S):
    return None
  return mode


EXP_CMD_SERVICE = "opviewIntersection"


def exp_command_mode_from_sm(sm: Any, now: float | None = None) -> str | None:
  """sunnypilot 系規劃器用（2026-12-09）：SubMaster 裡 opviewd 發的 opviewIntersection 訊息，有效時間（ttlMs）內的指令；
  沒收過、過期、'none' → None（不介入）。有效時間從 opviewd 發出訊息的時間（logMonoTime，time.monotonic）算起。
  SubMaster 沒訂這個服務（分支沒加）也不丟例外。"""
  try:
    mono = sm.logMonoTime.get(EXP_CMD_SERVICE, 0)
  except AttributeError:
    return None
  if not mono:
    return None
  msg = sm[EXP_CMD_SERVICE]
  now = time.monotonic() if now is None else now
  return exp_command_mode(str(msg.mode), now - mono * 1e-9, msg.ttlMs / 1000.)


def handle_exp_command(payload: Any, path: str = EXP_CMD_FILE, now: float | None = None) -> tuple[int, dict]:
  """POST（dragonpilot 系）：驗證後寫入 path。回傳 (HTTP 狀態, JSON)。"""
  status, rec = parse_exp_command(payload)
  if status != 200:
    return status, rec
  rec = {"t": time.monotonic() if now is None else now, **rec}
  tmp = f"{path}.{os.getpid()}.tmp"
  with open(tmp, "w") as f:
    json.dump(rec, f, ensure_ascii=False)
  os.replace(tmp, path)
  return 200, {"ok": True}


class ExpCommandReader:
  """規劃器用（每幀呼叫，實際讀檔最多每 READ_EVERY_S 一次）：opview 目前有效的指令，'blended' / 'acc' / None（不介入）。"""
  READ_EVERY_S = 0.1

  def __init__(self, path: str = EXP_CMD_FILE):
    self.path = path
    self._rec: dict | None = None
    self._read_t = -1e9

  def mode(self, now: float | None = None) -> str | None:
    now = time.monotonic() if now is None else now
    if now - self._read_t >= self.READ_EVERY_S:
      self._read_t = now
      try:
        with open(self.path) as f:
          self._rec = json.load(f)
      except (OSError, ValueError):
        self._rec = None
    r = self._rec
    if not isinstance(r, dict) or not isinstance(r.get("t"), (int, float)):
      return None
    return exp_command_mode(r.get("mode"), now - float(r["t"]), r.get("ttl_s"))

  @property
  def last(self) -> dict | None:
    """最近一次讀到的指令（log / 除錯用）"""
    return self._rec if isinstance(self._rec, dict) else None
