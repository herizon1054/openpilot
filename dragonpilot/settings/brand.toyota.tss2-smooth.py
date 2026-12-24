from dragonpilot.settings import tr

# dp - ported from sunnypilot master (ToyotaTSS2Smooth)
ITEMS = [
  {
    "section": "Toyota / Lexus",
    "key": "dp_toyota_tss2_smooth",
    "needs_restart": True,
    "type": "toggle_item",
    "title": lambda: tr("TSS2 Smooth Longitudinal (Alpha)"),
    "description": lambda: tr("Enable smoother longitudinal control for TSS2 vehicles. Uses a custom speed-dependent integral gain curve for smoother traffic driving.<br>Requires a TSS2 vehicle with openpilot longitudinal control. Takes effect after the car is restarted.<br>Ported from sunnypilot."),
    "flags": "PERSISTENT",
    "param_type": "BOOL",
    "default": "0",
    "car_param": True,
  },
]
