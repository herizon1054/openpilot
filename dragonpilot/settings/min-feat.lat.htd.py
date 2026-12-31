from dragonpilot.settings import tr

ITEMS = [
  {
    "section": "Lateral",
    "key": "dp_htd_enabled",
    "type": "toggle_item",
    "title": lambda: tr("Enable Human Turn Detection (HTD)"),
    "description": lambda: tr("Unavailable during auto cruise. Automatically pauses lateral control when the driver applies a large manual steering angle at speeds below 35 km/h, and smoothly resumes after the steering wheel is centered."),
    "flags": "PERSISTENT",
    "param_type": "BOOL",
    "default": "0",
  },
  {
    "section": "Lateral",
    "key": "dp_htd_turn_angle_threshold",
    "type": "spin_button_item",
    "title": lambda: tr("HTD Trigger Angle"),
    "description": lambda: tr("Driver steering angle that triggers HTD (degrees)."),
    "depends_on": "dp_htd_enabled",
    "flags": "PERSISTENT",
    "param_type": "INT",
    "default": "60",
    "min_val": 60,
    "max_val": 120,
    "step": 5,
    "suffix": lambda: tr(" °"),
  },
]
