"""dp - 設定頁用的 Params：寫入不等硬碟，讀回時先給剛寫的值。

Params.put(block=True) 要等兩次 fsync；正在下載圖資、寫行車記錄時可能要等很久，畫面會整個停住。
put(block=False) 不用等，但馬上讀會讀到舊值（附屬選項不會變色、開關跳回去）。這裡記住剛寫的值，直到硬碟上的追上。
"""
import time

KEEP_S = 10.0   # 這麼久還沒追上就相信檔案（寫入失敗，或 dashy 又改了）


class PendingParams:
  def __init__(self, params):
    self._params = params
    self._pending: dict[str, tuple[float, object]] = {}

  def put(self, key: str, value, block: bool = False) -> None:
    self._pending[key] = (time.monotonic(), value)
    if isinstance(value, bool):
      self._params.put_bool(key, value)
    else:
      self._params.put(key, value)

  put_bool = put

  def get(self, key: str):
    value = self._params.get(key)
    if key in self._pending:
      t, written = self._pending[key]
      if value != written and time.monotonic() - t < KEEP_S:
        return written
      del self._pending[key]
    return value

  def get_bool(self, key: str) -> bool:
    return bool(self.get(key)) if key in self._pending else self._params.get_bool(key)
