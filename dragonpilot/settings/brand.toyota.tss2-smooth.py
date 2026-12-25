from dragonpilot.settings import tr

# dp - ported from sunnypilot master (ToyotaTSS2Smooth)
ITEMS = [
  {
    "section": "Toyota / Lexus",
    "key": "dp_toyota_tss2_smooth",
    "needs_restart": True,
    "type": "toggle_item",
    "title": lambda: tr("TSS2 Smooth Longitudinal (Alpha)"),
    "description": lambda: tr("Changes how quickly the car corrects when its actual acceleration misses the target: faster at about 9-30 km/h, gentler at other speeds. Following distance and braking limits are unchanged. Requires a TSS2 vehicle with openpilot longitudinal control. Takes effect after the car is restarted. Ported from sunnypilot."),
    "flags": "PERSISTENT",
    "param_type": "BOOL",
    "default": "0",
    "car_param": True,
  },
]
