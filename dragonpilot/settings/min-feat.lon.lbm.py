from dragonpilot.settings import tr

ITEMS = [
  {
    "section": "Longitudinal",
    "key": "dp_lon_lbm",
    "needs_restart": True,
    "type": "toggle_item",
    "title": lambda: tr("Long Blend Mode (LBM)"),
    "description": lambda: tr("Blends ACC and e2e longitudinal control based on brake-disengage predictions; pure e2e below 30 km/h."),
    "flags": "PERSISTENT",
    "param_type": "BOOL",
    "default": "0",
    "lon_param": True,
  },
]
