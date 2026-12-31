from dragonpilot.settings import tr

ITEMS = [
  {
    "section": "Longitudinal",
    "key": "dp_lon_dtsc",
    "type": "toggle_item",
    "title": lambda: tr("Dynamic Turn Speed Control (DTSC)"),
    "description": lambda: tr("DTSC automatically adjusts the vehicle's predicted speed based on upcoming road curvature and grip conditions.<br>Based on dragonpilot DTSC (Rick Lan), concept from the openpilot TACO branch."),
    "flags": "PERSISTENT",
    "param_type": "BOOL",
    "default": "0",
  },
]
