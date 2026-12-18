from dragonpilot.settings import tr

ITEMS = [
  {
    "section": "Longitudinal",
    "key": "dp_lon_accel_personality_enabled",
    "type": "toggle_item",
    "title": lambda: tr("Accel Personality"),
    "description": lambda: tr("Limit cruise acceleration with Eco/Normal/Sport curves, with ramp-off near cruise speed."),
    "condition": "openpilotLongitudinalControl",
    "flags": "PERSISTENT",
    "param_type": "BOOL",
    "default": "0",
  },
  {
    "section": "Longitudinal",
    "key": "dp_lon_accel_personality",
    "type": "text_spin_button_item",
    "title": lambda: tr("Accel Personality Mode"),
    "description": lambda: tr("Eco: gentlest acceleration.<br>Normal: balanced.<br>Sport: strongest acceleration."),
    "options": [lambda: tr("Eco"), lambda: tr("Normal"), lambda: tr("Sport")],
    "condition": "openpilotLongitudinalControl",
    "flags": "PERSISTENT",
    "param_type": "INT",
    "default": "1",
  },
]
