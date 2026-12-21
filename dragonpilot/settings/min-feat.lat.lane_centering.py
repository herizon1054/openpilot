from dragonpilot.settings import tr

# dp - LCA: lane centering is sunnypilot Blendful ported verbatim into modeld
# (dragonpilot/selfdrive/modeld/blendful.py, license: LICENSE.sunnypilot.md next to it).
# Title keeps sunnypilot's own feature name and the description carries the acknowledgment
# sunnypilot's custom license requires to be visibly mentioned (clause 3). Blendful has no tuning knobs, so the former
# dp_lane_centering_e2e_authority / dp_lane_centering_pause_on_signal settings were removed.
ITEMS = [
  {
    "section": "Lateral",
    "key": "dp_lane_centering",
    "type": "toggle_item",
    "title": lambda: tr("Blendful (sunnypilot)"),
    "description": lambda: tr("Adds a gentle nudge toward lane center on top of the model's own steering, stronger "
                              "when lane lines are clear. Yields around obstacles. This project uses software from "
                              "Haibin Wen and SUNNYPILOT LLC and is licensed under a custom license requiring "
                              "permission for use."),
    "flags": "PERSISTENT",
    "param_type": "BOOL",
    "default": "0",
  },
]
