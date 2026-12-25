# Longitudinal Mode storage only. The setting itself is at the end of openpilot.developer.py (dashy) and
# in selfdrive/ui/layouts/settings/lon_mode_item.py (tici/tizi).
ITEMS = [
  {"key": "dp_lon_mode", "flags": "PERSISTENT", "param_type": "INT", "default": "1"},
  # written by card.py
  {"key": "dp_lon_mode_caps", "flags": "PERSISTENT", "param_type": "INT"},
  {"key": "dp_lon_mode_car", "flags": "PERSISTENT", "param_type": "STRING"},
]
