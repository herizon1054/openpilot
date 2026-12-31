from dragonpilot.settings import tr

# dp - LCA: lane centering is sunnypilot Blendful ported verbatim into modeld
# (dragonpilot/selfdrive/modeld/blendful.py, license: LICENSE.sunnypilot.md next to it).
# Title names the sunnypilot feature (Blendful) and the description carries the acknowledgment
# sunnypilot's custom license requires to be visibly mentioned (clause 3). Blendful has no tuning knobs, so the former
# dp_lane_centering_e2e_authority / dp_lane_centering_pause_on_signal settings were removed.
# Param renamed dp_lane_centering -> dp_lat_blendful (2026-12-22): the toggle starts OFF again after update.
ITEMS = [
  {
    "section": "Lateral",
    "key": "dp_lat_blendful",
    "type": "toggle_item",
    "title": lambda: tr("Lane Centering (Blendful)"),
    "description": lambda: tr("Adds a gentle nudge toward lane center on top of the model's own steering, stronger "
                              "when lane lines are clear. Yields around obstacles. Turns on at 50 km/h and off at "
                              "40 km/h. This project uses software from "
                              "Haibin Wen and SUNNYPILOT LLC and is licensed under a custom license requiring "
                              "permission for use."),
    "flags": "PERSISTENT",
    "param_type": "BOOL",
    "default": "0",
  },
  # dp1.0_crazy (not in sunnypilot): scales the nudge Blendful returns; 100% = unchanged (bit-identical).
  # Read by modeld every 60 frames and ramped, so it applies while driving without a restart.
  {
    "section": "Lateral",
    "key": "dp_lat_blendful_ratio",
    "type": "spin_button_item",
    "title": lambda: tr("+ Lane Centering Strength"),
    "description": lambda: tr("How much of the Blendful lane-center nudge is applied. 100% = full strength (default). "
                              "Lower values nudge less. Applied while driving within a few seconds."),
    "depends_on": "dp_lat_blendful",
    "default": "100",
    "min_val": 50,
    "max_val": 100,
    "step": 10,
    "suffix": lambda: "%",
    "flags": "PERSISTENT",
    "param_type": "INT",
  },
]
