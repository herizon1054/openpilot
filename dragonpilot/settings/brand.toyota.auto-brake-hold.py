from dragonpilot.settings import tr

ITEMS = [
  {
    "section": "Toyota / Lexus",
    "key": "dp_toyota_auto_brake_hold",
    "needs_restart": True,
    "type": "text_spin_button_item",
    "title": lambda: tr("Auto Brake Hold (TSS2, Hybrid Only) Beta"),
    "description": lambda: tr("<b>Hybrid models only (not supported on gasoline models).</b><br>For vehicles without a factory Auto Hold. Holds the car at a standstill using the PCS brake once stopped for 2 seconds with cruise disengaged. Press the gas to release; press the brake again to release and restart the timer.<br>Off: Disabled.<br>On: Active whenever in Drive (D).<br>Speed: Active in Drive (D) only after exceeding 18 km/h (5 m/s) since shifting into D.<br>Requires a TSS2 camera-ACC vehicle with openpilot longitudinal control. Takes effect after the car is restarted."),
    "options": [lambda: tr("Off"), lambda: tr("On"), lambda: tr("Speed")],
    "default": "0",
    "flags": "PERSISTENT",
    "param_type": "INT",
  },
  # Param-only declarations (no UI, no storage): card.py expands the INT
  # mode above into these two bool keys in DP_CAR for the Toyota interface.
  # generate_dp_params.py requires every DP_CAR consumer key to be declared
  # here; without them the build-time consumer check fails.
  {"key": "dp_toyota_auto_brake_hold", "car_param": True},
  {"key": "dp_toyota_auto_brake_hold_speed", "car_param": True},
]
