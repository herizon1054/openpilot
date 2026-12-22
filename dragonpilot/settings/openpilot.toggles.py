"""
Mirror of upstream openpilot's TogglesLayout settings for the dashy web UI.

The device's own Toggles panel remains the source of truth for the device touchscreen.
These entries surface the same params in dashy so a user on a small-screen device
(comma4 / mici) can flip them from their phone instead.

Items are gated by `condition: "DASHY"` so they only render in the web context —
dashy's settings-context dict sets DASHY=True; the device dp panel leaves it unset
(falsy), hiding these to avoid duplicating the existing Toggles tab.

No flags/param_type/default on items: the params are owned by upstream openpilot
and already declared in common/params_keys.h. generate_settings.py won't emit
duplicates because these have no flags+param_type pair.

Drift detection: see system/tests/test_openpilot_mirror.py.
"""
from dragonpilot.settings import tr
from openpilot.selfdrive.ui.layouts.settings.toggles import DESCRIPTIONS as _TOGGLES_DESC

_SEC = "Openpilot"
_DASHY = "DASHY"

ITEMS = [
  {
    "section": _SEC, "key": "OpenpilotEnabledToggle", "type": "toggle_item",
    "title": lambda: tr("Enable openpilot"),
    "description": lambda: tr(_TOGGLES_DESC["OpenpilotEnabledToggle"]),
    "needs_restart": True,
    "condition": _DASHY,
  },
  # dp v1.0 port - ExperimentalMode param no longer exists (v1.0 always blends e2e), item removed
  {
    "section": _SEC, "key": "DisengageOnAccelerator", "type": "toggle_item",
    "title": lambda: tr("Disengage on Accelerator Pedal"),
    "description": lambda: tr(_TOGGLES_DESC["DisengageOnAccelerator"]),
    "condition": _DASHY,
  },
  {
    "section": _SEC, "key": "IsLdwEnabled", "type": "toggle_item",
    "title": lambda: tr("Enable Lane Departure Warnings"),
    "description": lambda: tr(_TOGGLES_DESC["IsLdwEnabled"]),
    "condition": _DASHY,
  },
  {
    "section": _SEC, "key": "AlwaysOnDM", "type": "toggle_item",
    "title": lambda: tr("Always-On Driver Monitoring"),
    "description": lambda: tr(_TOGGLES_DESC["AlwaysOnDM"]),
    "condition": _DASHY,
  },
  {
    "section": _SEC, "key": "RecordFront", "type": "toggle_item",
    "title": lambda: tr("Record and Upload Driver Camera"),
    "description": lambda: tr(_TOGGLES_DESC["RecordFront"]),
    "needs_restart": True,
    "condition": _DASHY,
  },
  {
    "section": _SEC, "key": "RecordAudio", "type": "toggle_item",
    "title": lambda: tr("Record and Upload Microphone Audio"),
    "description": lambda: tr(_TOGGLES_DESC["RecordAudio"]),
    "needs_restart": True,
    "condition": _DASHY,
  },
  {
    "section": _SEC, "key": "IsMetric", "type": "toggle_item",
    "title": lambda: tr("Use Metric System"),
    "description": lambda: tr(_TOGGLES_DESC["IsMetric"]),
    "condition": _DASHY,
  },
  {
    "section": _SEC, "key": "DisableLogging", "type": "toggle_item",
    "title": lambda: tr("Disable Logging"),
    "description": lambda: tr(_TOGGLES_DESC["DisableLogging"]),
    "condition": _DASHY,
  },
  {
    "section": _SEC, "key": "DisableUpdates", "type": "toggle_item",
    "title": lambda: tr("Disable Updates"),
    "description": lambda: tr(_TOGGLES_DESC["DisableUpdates"]),
    "condition": _DASHY,
  },
  # Longitudinal driving personality — text_spin selector mirroring upstream's multi-button widget.
  {
    "section": _SEC, "key": "LongitudinalPersonality", "type": "text_spin_button_item",
    "title": lambda: tr("Driving Personality"),
    "description": lambda: tr(_TOGGLES_DESC["LongitudinalPersonality"]),
    "options": [lambda: tr("Aggressive"), lambda: tr("Standard"), lambda: tr("Relaxed")],
    "default": "1",  # Standard
    # dp - 2026-12-22 恢復 DASHY gate：9329a37 拿掉後，tici（C3/C3X）的 dp 頁和「切換」頁各有一個駕駛風格，重複出現。
    # 裝置上照原廠在「切換」頁（tici）/ 駕駛設定（mici）選；dashy 網頁仍可選。
    "condition": _DASHY,
  },
]
