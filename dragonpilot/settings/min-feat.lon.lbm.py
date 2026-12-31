from dragonpilot.settings import tr

ITEMS = [
  {
    "section": "Longitudinal",
    "key": "dp_lon_lbm",
    "needs_restart": True,
    "type": "toggle_item",
    "title": lambda: tr("Long Blend Mode (LBM)"),
    "title_note": lambda: tr("Not for eGPU"),
    "description": lambda: tr("Blends ACC and e2e longitudinal control based on brake-press predictions; pure e2e below 20 km/h. With the eGPU model running, pure e2e starts below 70 km/h and ends above 80 km/h."),
    "flags": "PERSISTENT",
    "param_type": "BOOL",
    "default": "0",
    "lon_param": True,
    "open_page": "OSM/E2E",
  },
]
