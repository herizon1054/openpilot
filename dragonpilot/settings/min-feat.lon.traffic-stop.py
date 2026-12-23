from dragonpilot.settings import tr

ITEMS = [
  {
    "section": "Longitudinal",
    "key": "dp_lon_traffic_stop",
    "needs_restart": True,
    "type": "toggle_item",
    "title": lambda: tr("Red Light Stop Distance Adjustment (beta)"),
    "description": lambda: tr("The driving model (e2e) decides whether to stop. This turns its planned stop point into a fixed virtual stop line for the MPC, so red light stops are steadier and the stop distance can be adjusted. When off, or when the model plans the stop too late, e2e stops the car by itself. The model plans a stop point; it does not report the light color. Works with both the small and the big (chestnut) model. Above 50 km/h with opview connected, it only steps in where opview's map shows an intersection ahead."),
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
