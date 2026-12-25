from dragonpilot.settings import tr

# dpLonCaps comes from dp_lon_mode_caps (see selfdrive/controls/lib/lon_mode.py):
#   1 stock only, 2 openpilot only, 3 both / default stock, 4 both / default openpilot
# Alpha cars (3) use the upstream param directly, so the mici developer toggle keeps working and
# both always agree. index 0/1 maps onto its BOOL.
# 0 (no car identified yet) shows a placeholder. "fixed" items only display: nothing is stored.
ITEMS = [
  {
    "section": "Longitudinal",
    "key": "AlphaLongitudinalEnabled",
    "needs_restart": True,
    "blocked_when_engaged": True,
    "type": "text_spin_button_item",
    "title": lambda: tr("Longitudinal Mode"),
    "description": lambda: tr("Who controls gas and brake. Steering always runs through openpilot.<br>Stock: the car's built-in ACC.<br>OP Long: openpilot longitudinal control.<br>This car defaults to Stock. <b>WARNING: openpilot longitudinal is in alpha for this car and may disable Automatic Emergency Braking (AEB).</b>"),
    "options": [lambda: tr("Stock ACC"), lambda: tr("OP Long")],
    "default": "0",
    "condition": "dpLonCaps == 3",
    "callback": "_on_alpha_lon_mode",
  },
  {
    "section": "Longitudinal",
    "key": "dp_lon_mode",
    "needs_restart": True,
    "blocked_when_engaged": True,
    "type": "text_spin_button_item",
    "title": lambda: tr("Longitudinal Mode"),
    "description": lambda: tr("Who controls gas and brake. Steering always runs through openpilot.<br>Stock: the car's built-in ACC.<br>OP Long: openpilot longitudinal control.<br>This car defaults to openpilot."),
    "options": [lambda: tr("Stock ACC"), lambda: tr("OP Long")],
    "default": "1",
    "condition": "dpLonCaps == 4",
    "callback": "_on_lon_mode",
    "flags": "PERSISTENT",
    "param_type": "INT",
  },
  {
    "section": "Longitudinal",
    "key": "dp_lon_mode_stock_only",
    "type": "text_spin_button_item",
    "title": lambda: tr("Longitudinal Mode"),
    "description": lambda: tr("openpilot longitudinal control is not supported on this car, the built-in ACC handles gas and brake."),
    "options": [lambda: tr("Stock ACC")],
    "condition": "dpLonCaps == 1",
    "fixed": True,
  },
  {
    "section": "Longitudinal",
    "key": "dp_lon_mode_openpilot_only",
    "type": "text_spin_button_item",
    "title": lambda: tr("Longitudinal Mode"),
    "description": lambda: tr("Only openpilot longitudinal control is supported on this car, the built-in ACC cannot be used."),
    "options": [lambda: tr("OP Long")],
    "condition": "dpLonCaps == 2",
    "fixed": True,
  },
  {
    "section": "Longitudinal",
    "key": "dp_lon_mode_unknown",
    "type": "text_spin_button_item",
    "title": lambda: tr("Longitudinal Mode"),
    "description": lambda: tr("Start the car once so it can be identified, then the available modes are shown here."),
    "options": [lambda: tr("No car yet")],
    "condition": "dpLonCaps == 0",
    "fixed": True,
  },
  # Not settings, written by card.py
  {"key": "dp_lon_mode_caps", "flags": "PERSISTENT", "param_type": "INT"},
  {"key": "dp_lon_mode_car", "flags": "PERSISTENT", "param_type": "STRING"},
]
