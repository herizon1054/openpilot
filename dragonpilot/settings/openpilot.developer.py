"""
Mirror of upstream openpilot's DeveloperLayout settings for the dashy web UI.

See openpilot.toggles.py for the rationale (DASHY-gated, no param_type, etc.).

Notes:
- AlphaLongitudinalEnabled is shown as Longitudinal Mode instead (end of this file).
- JoystickDebugMode / LongitudinalManeuverMode are
  hidden on release builds in the device UI (DeveloperLayout._update_toggles).
  Mirror them with `condition: "DASHY and not IS_RELEASE"` so release-branch
  dashy hides them too.
- SSH Keys: rendered as a text_input (GithubUsername) + text_display
  (GithubSshKeys) + clear button. The actual github.com fetch is handled by
  the dashy action endpoint /api/action/ssh_key_set since it has side effects
  (HTTP request, atomic two-param write, error handling) that don't fit a
  declarative "set this param" model.
- "Show Last Errors": text_display of dp_dev_last_log — the device modal is
  also still available via the existing DeveloperLayout button.
"""
from dragonpilot.settings import tr
from openpilot.selfdrive.ui.layouts.settings.developer import DESCRIPTIONS as _DEV_DESC

_SEC = "Developer"
_DASHY = "DASHY"
_DASHY_ALPHA = "DASHY and not IS_RELEASE"

ITEMS = [
  {
    "section": _SEC, "key": "AdbEnabled", "type": "toggle_item",
    "title": lambda: tr("Enable ADB"),
    "description": lambda: tr(_DEV_DESC["enable_adb"]),
    "condition": _DASHY,
  },
  {
    "section": _SEC, "key": "SshEnabled", "type": "toggle_item",
    "title": lambda: tr("Enable SSH"),
    "condition": _DASHY,
  },
  {
    "section": _SEC, "key": "JoystickDebugMode", "type": "toggle_item",
    "title": lambda: tr("Joystick Debug Mode"),
    "condition": _DASHY_ALPHA,
  },
  {
    "section": _SEC, "key": "LongitudinalManeuverMode", "type": "toggle_item",
    "title": lambda: tr("Longitudinal Maneuver Mode"),
    "condition": _DASHY_ALPHA,
  },
  {
    "section": _SEC, "key": "ShowDebugInfo", "type": "toggle_item",
    "title": lambda: tr("UI Debug Mode"),
    "condition": _DASHY,
  },

  # SSH Keys — typed input + display + clear. github.com fetch lives in the
  # dashy ssh_key_set action; see dragonpilot/dashy/serverd.py.
  {
    "section": _SEC, "key": "GithubUsername", "type": "text_input_item",
    "title": lambda: tr("GitHub Username (SSH Keys)"),
    "description": lambda: tr(_DEV_DESC["ssh_key"]),
    "action": "ssh_key_set",
    "condition": _DASHY,
  },
  {
    "section": _SEC, "key": "GithubSshKeys", "type": "text_display_item",
    "title": lambda: tr("Stored SSH Keys"),
    "condition": _DASHY,
  },
  {
    "section": _SEC, "key": "ssh_key_clear", "type": "action_item",
    "title": lambda: tr("Clear SSH Keys"),
    "action": "ssh_key_clear",
    "condition": _DASHY,
  },

  # Last error log — read-only display of dp_dev_last_log (already declared by
  # core-feat/panel). Device side still has the "Show Last Errors" modal button.
  {
    "section": _SEC, "key": "dp_dev_last_log", "type": "text_display_item",
    "title": lambda: tr("Last Errors"),
    "condition": _DASHY,
  },

  # dp - Longitudinal Mode, one entry per dp_lon_mode_caps (see selfdrive/controls/lib/lon_mode.py):
  #   0 no car identified yet, 1 stock only, 2 openpilot only, 3 both / default stock, 4 both / default openpilot
  # Alpha cars (3) use the upstream param directly, so the mici developer toggle always agrees; index 0/1
  # maps onto its BOOL. "fixed" items only display. Keep the texts in sync with lon_mode_item.py (tici/tizi).
  {
    "section": _SEC,
    "key": "AlphaLongitudinalEnabled",
    "needs_restart": True,
    "blocked_when_engaged": True,
    "type": "text_spin_button_item",
    "title": lambda: tr("Longitudinal Mode"),
    "description": lambda: tr("Who controls gas and brake. Steering always runs through openpilot.<br>Stock: the car's built-in ACC.<br>OP Long: openpilot longitudinal control.<br>This car defaults to Stock. <b>WARNING: openpilot longitudinal is in alpha for this car and may disable Automatic Emergency Braking (AEB).</b>"),
    "options": [lambda: tr("Stock ACC"), lambda: tr("OP Long")],
    "default": "0",
    "condition": "DASHY and dpLonCaps == 3",
  },
  {
    "section": _SEC,
    "key": "dp_lon_mode",
    "needs_restart": True,
    "blocked_when_engaged": True,
    "type": "text_spin_button_item",
    "title": lambda: tr("Longitudinal Mode"),
    "description": lambda: tr("Who controls gas and brake. Steering always runs through openpilot.<br>Stock: the car's built-in ACC.<br>OP Long: openpilot longitudinal control.<br>This car defaults to openpilot."),
    "options": [lambda: tr("Stock ACC"), lambda: tr("OP Long")],
    "default": "1",
    "condition": "DASHY and dpLonCaps == 4",
  },
  {
    "section": _SEC,
    "key": "dp_lon_mode_stock_only",
    "type": "text_spin_button_item",
    "title": lambda: tr("Longitudinal Mode"),
    "description": lambda: tr("openpilot longitudinal control is not supported on this car, the built-in ACC handles gas and brake."),
    "options": [lambda: tr("Stock ACC")],
    "condition": "DASHY and dpLonCaps == 1",
    "fixed": True,
  },
  {
    "section": _SEC,
    "key": "dp_lon_mode_openpilot_only",
    "type": "text_spin_button_item",
    "title": lambda: tr("Longitudinal Mode"),
    "description": lambda: tr("Only openpilot longitudinal control is supported on this car, the built-in ACC cannot be used."),
    "options": [lambda: tr("OP Long")],
    "condition": "DASHY and dpLonCaps == 2",
    "fixed": True,
  },
  {
    "section": _SEC,
    "key": "dp_lon_mode_unknown",
    "type": "text_spin_button_item",
    "title": lambda: tr("Longitudinal Mode"),
    "description": lambda: tr("Start the car once so it can be identified, then the available modes are shown here."),
    "options": [lambda: tr("No car yet")],
    "condition": "DASHY and dpLonCaps == 0",
    "fixed": True,
  },
]
