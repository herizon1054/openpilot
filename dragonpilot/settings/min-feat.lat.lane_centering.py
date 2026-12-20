from dragonpilot.settings import tr

ITEMS = [
  {
    "section": "Lateral",
    "key": "dp_lane_centering",
    "type": "toggle_item",
    "title": lambda: tr("Lane Centering Assist (LCA)"),
    "description": lambda: tr("Experimentally bias the model's desired curvature toward the detected lane "
                              "center above 30 km/h. Uses multi-point fitting, single-line continuity, and "
                              "speed-scaled lateral jerk limits inspired by sunnypilot Blendful."),
    "flags": "PERSISTENT",
    "param_type": "BOOL",
    "default": "0",
  },
  {
    "section": "Lateral",
    "key": "dp_lane_centering_e2e_authority",
    "type": "spin_button_item",
    "title": lambda: tr("Lane Centering E2E Override"),
    "description": lambda: tr("Controls both everyday cruising centering firmness and how much a confident "
                              "E2E model path can override lane centering when swerving or cutting curves "
                              "(ramps toward 100% below 60 km/h). 0% = strongest lane centering with no E2E "
                              "override; 100% = lightest cruising assist (30%) and full E2E override when "
                              "avoiding obstacles."),
    "flags": "PERSISTENT",
    "param_type": "INT",
    "default": "80",
    "min_val": 0,
    "max_val": 100,
    "step": 5,
    "suffix": lambda: tr("%"),
    "depends_on": "dp_lane_centering == 1",
  },
  {
    "section": "Lateral",
    "key": "dp_lane_centering_pause_on_signal",
    "type": "toggle_item",
    "title": lambda: tr("Pause Lane Centering on Turn Signal"),
    "description": lambda: tr("Fade the lane-centering correction out while a turn signal is active so it "
                              "does not fight a lane change or turn."),
    "flags": "PERSISTENT",
    "param_type": "BOOL",
    "default": "0",
    "depends_on": "dp_lane_centering == 1",
  },
]
