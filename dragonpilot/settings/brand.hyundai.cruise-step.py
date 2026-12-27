from dragonpilot.settings import tr

ITEMS = [
  {
    "section": "HKG",
    "key": "dp_hkg_cruise_step",
    "type": "text_spin_button_item",
    "title": lambda: tr("Cruise Button Step (Short Press)"),
    "description": lambda: tr("How much one short press of RES+ / SET- changes the set speed. 5 and 10 jump to the next multiple (43 becomes 50 with 10). Holding the button still changes by 5.<br>Requires openpilot longitudinal control; with the factory SCC the car decides the step. Takes effect immediately."),
    "options": [lambda: "1", lambda: "5", lambda: "10"],
    "default": "0",
    "brands": ["hyundai"],
    "condition": "openpilotLongitudinalControl",
    "flags": "PERSISTENT",
    "param_type": "INT",
  },
]
