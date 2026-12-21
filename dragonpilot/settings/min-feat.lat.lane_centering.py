from dragonpilot.settings import tr

# dp - LCA: lane centering is sunnypilot Blendful ported verbatim into modeld
# (dragonpilot/selfdrive/modeld/blendful.py). Blendful has no tuning knobs, so the former
# dp_lane_centering_e2e_authority / dp_lane_centering_pause_on_signal settings were removed.
ITEMS = [
  {
    "section": "Lateral",
    "key": "dp_lane_centering",
    "type": "toggle_item",
    "title": lambda: tr("Lane Centering Assist (Blendful)"),
    "description": lambda: tr("Adds a gentle nudge toward lane center on top of the model's own steering, stronger "
                              "when lane lines are clear. Yields around obstacles. Ported from sunnypilot Blendful."),
    "flags": "PERSISTENT",
    "param_type": "BOOL",
    "default": "0",
  },
]
