from dragonpilot.settings import tr

ITEMS = [
  {
    "section": "Longitudinal",
    "key": "dp_lon_traffic_stop",
    "needs_restart": True,
    "type": "toggle_item",
    "title": lambda: tr("Red Light Stop Distance Adjustment (beta)"),
    "description": lambda: tr("When the driving model (e2e) plans a stop, its stop point is given to the MPC, so red light stops are more accurate and steadier and the stop distance can be adjusted. If the model plans the stop too late, e2e stops the car by itself. Works with both the small and the big (chestnut) model. At a green light it waits about 0.7 s to confirm before starting; with the left blinker on, press the gas to start. Above 50 km/h with Dynamic E2E (OSM) on, it only steps in where the map shows an intersection ahead. The model gives a stop point, not a light color, and can be wrong: always be ready to take over."),
    "flags": "PERSISTENT",
    "param_type": "BOOL",
    "default": "0",
    "lon_param": True,
  },
  {
    "section": "Longitudinal",
    "key": "dp_lon_traffic_stop_offset_m",
    "type": "spin_button_item",
    "title": lambda: tr("+ Stop Distance Offset"),
    "description": lambda: tr("Positive = stop earlier, further from the stop line. Negative = stop closer to the stop line. 0 = default. For example, +2 stops about 2 m earlier. Negative values cannot stop closer than e2e's own stop point. Applied live."),
    "default": "0",
    "min_val": -5,
    "max_val": 5,
    "step": 1,
    "suffix": lambda: tr("m"),
    "depends_on": "dp_lon_traffic_stop == 1",
    "flags": "PERSISTENT",
    "param_type": "INT",
  },

]
