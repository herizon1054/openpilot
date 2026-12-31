# dp - "Show Last Errors" (dp_dev_last_log). dev-alpha stored the traceback from
# openpilot/system/sentry.py:capture_exception(); v1.0 dropped sentry.py, so the
# manager's crash handlers call this instead. Never raise from a crash handler.
import traceback

from openpilot.common.params import Params


def save_exception(exc_text: str | None = None) -> None:
  try:
    text = exc_text if exc_text is not None else traceback.format_exc()
    Params().put("dp_dev_last_log", "\n".join(text.splitlines()) + "\n")
  except Exception:
    pass
