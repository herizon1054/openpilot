from dragonpilot.settings import tr

ITEMS = [
  {
    "section": "Longitudinal",
    "key": "dp_lon_accel_personality_enabled",
    "type": "toggle_item",
    "title": lambda: tr("Accel Personality + ACM"),
    "description": lambda: tr("Limit cruise acceleration with Eco/Normal/Sport curves, with ramp-off near cruise speed, and coast instead of braking when over the set speed.<br>Includes Adaptive Coasting Mode (ACM): slows down early and gently (up to 1 m/s²) when approaching a slower or stopped lead.<br>From Candy0707's openpilot."),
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
    "flags": "PERSISTENT",
    "param_type": "INT",
    "default": "1",
  },
]
