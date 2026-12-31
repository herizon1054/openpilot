from dragonpilot.settings import tr

ITEMS = [
  {
    "section": "Longitudinal",
    "key": "dp_lon_apm",
    "needs_restart": True,
    "type": "toggle_item",
    "title": lambda: tr("Adaptive Personality Mode (APM)"),
    "description": lambda: tr("Departure only: after a full stop, switches personality to \"Aggressive\" while departing below 5 km/h, then restores your selected personality."),
    "flags": "PERSISTENT",
    "param_type": "BOOL",
    "default": "0",
    "lon_param": True,
  },
]
